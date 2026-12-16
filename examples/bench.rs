//! Time per 720p frame with the real models, per backend, level and background.
//!
//! ```text
//! cargo run --release --example bench --features rten -- [photo]
//! ```
//!
//! Measures every backend that is built in: ONNX Runtime with the feature `onnx` (needs
//! `ORT_DYLIB_PATH`, see the README; skipped with the reason when it can't be loaded) and RTen
//! with the feature `rten`. Prints the time to load both models, then the median and 90th
//! percentile per case, the model's share, and how many allocations and bytes one inference
//! takes through Rust's allocator (ONNX Runtime's own native allocations are not counted).
//! Without a photo it uses a synthetic picture, which the model may not see as a person, so the
//! edge work can be missing; pass a 16:9 photo of a person for realistic numbers.

#![cfg_attr(not(any(feature = "onnx", feature = "rten")), allow(unused))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bgmatte::{
    Background, BackgroundImage, Error, Frame, Level, ModelShape, Pipeline, PixelFormat, Segmenter,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const FRAMES: usize = 300;
const WARMUP: usize = 20;

/// Counts allocations on every thread (RTen allocates on its own threads) while switched on.
struct Counting;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded unchanged to the system allocator; the counters are atomics,
// which do not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Wraps a segmenter and adds up the time spent in it and the allocations it makes.
struct Timed<'a> {
    inner: &'a mut dyn Segmenter,
    spent: Duration,
    runs: usize,
}

impl Segmenter for Timed<'_> {
    fn shape(&self) -> ModelShape {
        self.inner.shape()
    }

    fn segment(&mut self, rgb: &[f32], timestamp: Duration, mask: &mut [f32]) -> Result<(), Error> {
        COUNTING.store(true, Ordering::Relaxed);
        let start = Instant::now();
        let result = self.inner.segment(rgb, timestamp, mask);
        self.spent += start.elapsed();
        COUNTING.store(false, Ordering::Relaxed);
        self.runs += 1;
        result
    }
}

fn percentile(times: &mut [Duration], p: f64) -> f64 {
    times.sort_unstable();
    let i = ((times.len() - 1) as f64 * p).round() as usize;
    times[i].as_secs_f64() * 1000.0
}

/// The picture as RGBA: the photo scaled to 720p, or a synthetic scene of bars with a lighter
/// head-and-shoulders shape in front.
fn picture(photo: Option<&str>) -> Result<image::RgbaImage, Box<dyn std::error::Error>> {
    if let Some(path) = photo {
        return Ok(image::open(path)?
            .resize_exact(WIDTH, HEIGHT, image::imageops::FilterType::Triangle)
            .into_rgba8());
    }
    Ok(image::RgbaImage::from_fn(WIDTH, HEIGHT, |x, y| {
        let (dx, dy) = (x as f32 - 640.0, y as f32 - 300.0);
        let head = dx * dx + dy * dy < 120.0 * 120.0;
        let body = y > 400 && (x as f32 - 640.0).abs() < 260.0;
        if head || body {
            image::Rgba([205, 160, 135, 255])
        } else if (x / 80) % 2 == 0 {
            image::Rgba([60, 70, 90, 255])
        } else {
            image::Rgba([180, 190, 170, 255])
        }
    }))
}

/// The same picture as NV12 (BT.601 limited range), the format most webcams deliver.
fn to_nv12(rgba: &image::RgbaImage) -> Vec<u8> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut nv12 = vec![0u8; PixelFormat::Nv12.frame_len(WIDTH, HEIGHT)];
    let yuv = |p: &image::Rgba<u8>| {
        let [r, g, b, _] = p.0.map(f32::from);
        (
            16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0,
            128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0,
            128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0,
        )
    };
    for (i, p) in rgba.pixels().enumerate() {
        nv12[i] = yuv(p).0.round() as u8;
    }
    for cy in 0..h / 2 {
        for cx in 0..w / 2 {
            let (_, u, v) = yuv(rgba.get_pixel(cx as u32 * 2, cy as u32 * 2));
            nv12[w * h + cy * w + cx * 2] = u.round() as u8;
            nv12[w * h + cy * w + cx * 2 + 1] = v.round() as u8;
        }
    }
    nv12
}

type Models = (Box<dyn Segmenter>, Box<dyn Segmenter>);
type Loader = Box<dyn Fn() -> Result<Models, Error>>;

/// The backends built in, each with a function that loads both models.
fn backends() -> Vec<(&'static str, Loader)> {
    let mut backends: Vec<(&'static str, Loader)> = Vec::new();
    #[cfg(feature = "onnx")]
    backends.push((
        "ONNX Runtime, 1 thread",
        Box::new(|| {
            bgmatte::availability()?;
            Ok((
                Box::new(bgmatte::OnnxSegmenter::new(ModelShape::Square)?) as Box<dyn Segmenter>,
                Box::new(bgmatte::OnnxSegmenter::new(ModelShape::Landscape)?) as Box<dyn Segmenter>,
            ))
        }),
    ));
    #[cfg(feature = "rten")]
    backends.push((
        "RTen",
        Box::new(|| {
            let pool = bgmatte::RtenThreadPool::default();
            Ok((
                Box::new(bgmatte::RtenSegmenter::new(ModelShape::Square, &pool)?)
                    as Box<dyn Segmenter>,
                Box::new(bgmatte::RtenSegmenter::new(ModelShape::Landscape, &pool)?)
                    as Box<dyn Segmenter>,
            ))
        }),
    ));
    backends
}

#[cfg(not(any(feature = "onnx", feature = "rten")))]
fn main() {
    eprintln!("Build with the feature onnx or rten (or both) to measure the bundled models.");
}

#[cfg(any(feature = "onnx", feature = "rten"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rgba = picture(std::env::args().nth(1).as_deref())?;
    let nv12 = to_nv12(&rgba);
    let image = Background::Image(Arc::new(BackgroundImage::from_rgb(
        image::RgbImage::from_fn(1920, 1080, |x, y| {
            image::Rgb([(x / 8) as u8, (y / 5) as u8, ((x + y) / 12) as u8])
        }),
    )));
    let blur = Background::Blur { strength: 50 };
    let cases = [
        ("Full, blur", Level::Full, blur.clone(), PixelFormat::Nv12),
        ("Full, image", Level::Full, image.clone(), PixelFormat::Nv12),
        ("Light, blur", Level::Light, blur.clone(), PixelFormat::Nv12),
        ("Light, image", Level::Light, image, PixelFormat::Nv12),
        ("Full, blur, RGBA", Level::Full, blur, PixelFormat::Rgba),
    ];
    println!("{FRAMES} frames of {WIDTH}x{HEIGHT} per case (after {WARMUP} warm-up frames)");
    for (backend, load) in backends() {
        let start = Instant::now();
        let (mut square, mut landscape) = match load() {
            Ok(models) => models,
            Err(err) => {
                println!("\n{backend}: skipped ({err})");
                continue;
            }
        };
        let init_ms = start.elapsed().as_secs_f64() * 1000.0;
        println!("\n{backend}: both models loaded in {init_ms:.2} ms");
        for (name, level, background, format) in cases.clone() {
            let segmenter: &mut dyn Segmenter = match level {
                Level::Full => square.as_mut(),
                Level::Light => landscape.as_mut(),
            };
            let mut timed = Timed {
                inner: segmenter,
                spent: Duration::ZERO,
                runs: 0,
            };
            let mut pipeline = Pipeline::new(WIDTH, HEIGHT, background)?;
            pipeline.set_level(level);
            let source: &[u8] = match format {
                PixelFormat::Nv12 => &nv12,
                _ => &rgba,
            };
            let mut frame = source.to_vec();
            let mut times = Vec::with_capacity(FRAMES);
            for i in 0..WARMUP + FRAMES {
                if i == WARMUP {
                    timed.spent = Duration::ZERO;
                    timed.runs = 0;
                    ALLOCATIONS.store(0, Ordering::Relaxed);
                    BYTES.store(0, Ordering::Relaxed);
                }
                frame.copy_from_slice(source);
                // 30 fps timestamps, so Light runs its model on every second frame.
                let timestamp = Duration::from_secs_f64(i as f64 / 30.0);
                let start = Instant::now();
                pipeline.process(
                    Frame::new(&mut frame, WIDTH, HEIGHT, format),
                    timestamp,
                    &mut timed,
                )?;
                if i >= WARMUP {
                    times.push(start.elapsed());
                }
            }
            let model_ms = timed.spent.as_secs_f64() * 1000.0 / FRAMES as f64;
            let runs = timed.runs.max(1);
            let inference_ms = timed.spent.as_secs_f64() * 1000.0 / runs as f64;
            let allocations = ALLOCATIONS.load(Ordering::Relaxed) / runs;
            let kib = BYTES.load(Ordering::Relaxed) / runs / 1024;
            let median = percentile(&mut times, 0.5);
            let p90 = percentile(&mut times, 0.9);
            println!(
                "{name:<17} median {median:6.2} ms   p90 {p90:6.2} ms   model {model_ms:5.2} ms/frame \
                 ({inference_ms:5.2} ms/inference, {allocations} allocations, {kib} KiB)"
            );
        }
    }
    Ok(())
}
