//! The per-frame path allocates nothing once the pipeline is warmed up.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

use bgmatte::{
    Background, BackgroundImage, Config, Effects, Frame, Level, ModelShape, Pipeline, PixelFormat,
    Quality, Segmenter, YuvEncoding,
};
use common::{H, RectSegmenter, W, frame, rgba_frame};

struct Counting;

thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

// SAFETY: every call is forwarded unchanged to the system allocator; the counter is a
// const-initialised thread-local, which does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.with(|c| c.set(c.get().map(|n| n + 1)));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT.with(|c| c.set(c.get().map(|n| n + 1)));
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations_per_run(
    pipeline: &mut Pipeline,
    segmenter: &mut dyn Segmenter,
    buffer: &mut [u8],
    format: PixelFormat,
) -> usize {
    let mut run = |i: u64| {
        pipeline
            .process(
                Frame::new(buffer, W as u32, H as u32, format),
                Duration::from_millis(33 * i),
                segmenter,
            )
            .expect("process");
    };
    for i in 0..3 {
        run(i);
    }
    COUNT.with(|c| c.set(Some(0)));
    for i in 3..13 {
        run(i);
    }
    COUNT.with(|c| c.replace(None)).unwrap_or_default()
}

#[test]
fn processing_frames_does_not_allocate() {
    let image = image::RgbImage::from_pixel(64, 64, image::Rgb([20, 120, 220]));
    let image = Background::Image(Arc::new(BackgroundImage::from_rgb(image)));
    let cases = [
        (
            Background::Blur { strength: 70 },
            Level::Full,
            ModelShape::Square,
        ),
        (
            Background::Blur { strength: 70 },
            Level::Light,
            ModelShape::Landscape,
        ),
        (image.clone(), Level::Full, ModelShape::Square),
        (image, Level::Light, ModelShape::Landscape),
    ];
    for (background, level, shape) in cases {
        for format in [PixelFormat::Nv12, PixelFormat::Rgba] {
            for encoding in [YuvEncoding::Bt601Limited, YuvEncoding::Bt709Full] {
                let mut buffer = match format {
                    PixelFormat::Nv12 => frame(),
                    _ => rgba_frame(),
                };
                let mut pipeline =
                    Pipeline::with_encoding(W as u32, H as u32, background.clone(), encoding)
                        .expect("pipeline");
                pipeline.set_level(level);
                let mut segmenter = RectSegmenter(shape);
                let count = allocations_per_run(&mut pipeline, &mut segmenter, &mut buffer, format);
                assert_eq!(count, 0, "{level:?} {format:?} {encoding:?}");
            }
        }
    }
}

#[test]
fn effects_do_not_allocate_after_warm_up_and_after_an_encoding_change() {
    for quality in [Quality::Best, Quality::Light] {
        let config = Config {
            quality,
            ..Config::new(30, Background::Blur { strength: 70 })
        };
        let mut effects = Effects::with_segmenters(config, |shape| {
            Ok(Box::new(RectSegmenter(shape)) as Box<dyn Segmenter>)
        });
        let mut buffer = frame();
        let mut n = 0u32;
        let mut run = |effects: &mut Effects| {
            effects
                .process(
                    Frame::nv12(&mut buffer, W as u32, H as u32),
                    Duration::from_millis(33) * n,
                )
                .expect("process");
            n += 1;
        };
        for encoding in [YuvEncoding::Bt709Limited, YuvEncoding::Bt601Full] {
            effects.set_encoding(encoding);
            for _ in 0..3 {
                run(&mut effects);
            }
            COUNT.with(|c| c.set(Some(0)));
            for _ in 0..10 {
                run(&mut effects);
            }
            effects.reset_history();
            run(&mut effects);
            let count = COUNT.with(|c| c.replace(None)).unwrap_or_default();
            assert_eq!(count, 0, "{quality:?} {encoding:?}");
        }
    }
}
