//! The one agreed exception to the allocation-free frame: RTen allocates during each inference.
//! This bounds it, so that growth from an RTen upgrade is noticed, and checks that the rest of
//! the frame still allocates nothing with RTen. Its own test binary because it counts the
//! allocations of every thread (RTen allocates on its pool's threads too).

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use bgmatte::{
    Background, Error, Frame, Level, ModelShape, Pipeline, RtenSegmenter, RtenThreadPool, Segmenter,
};
use common::{H, W, frame};

/// Allocations per inference allowed; RTen 0.28 makes about 400.
const MAX_ALLOCATIONS: usize = 600;
/// Bytes per inference allowed; RTen 0.28 allocates about 4.2 MiB (square) and 2.4 MiB
/// (landscape).
const MAX_BYTES: usize = 6 << 20;

struct Counting;

static COUNTING: AtomicBool = AtomicBool::new(false);
static IN_MODEL: AtomicBool = AtomicBool::new(false);
static MODEL_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static MODEL_BYTES: AtomicUsize = AtomicUsize::new(0);
static OTHER_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

fn count(size: usize) {
    if !COUNTING.load(Ordering::Relaxed) {
        return;
    }
    if IN_MODEL.load(Ordering::Relaxed) {
        MODEL_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        MODEL_BYTES.fetch_add(size, Ordering::Relaxed);
    } else {
        OTHER_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: every call is forwarded unchanged to the system allocator; the counters are atomics,
// which do not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Marks the time spent in the model and counts the inferences.
struct Marked {
    inner: RtenSegmenter,
    runs: usize,
}

impl Segmenter for Marked {
    fn shape(&self) -> ModelShape {
        self.inner.shape()
    }

    fn segment(&mut self, rgb: &[f32], timestamp: Duration, mask: &mut [f32]) -> Result<(), Error> {
        IN_MODEL.store(true, Ordering::Relaxed);
        let result = self.inner.segment(rgb, timestamp, mask);
        IN_MODEL.store(false, Ordering::Relaxed);
        self.runs += 1;
        result
    }
}

#[test]
fn rten_allocates_only_inside_the_inference_and_within_bounds() {
    let pool = RtenThreadPool::new(NonZeroUsize::new(2).expect("non-zero"));
    for (shape, level) in [
        (ModelShape::Square, Level::Full),
        (ModelShape::Landscape, Level::Light),
    ] {
        let mut segmenter = Marked {
            inner: RtenSegmenter::new(shape, &pool).expect("model"),
            runs: 0,
        };
        let mut pipeline =
            Pipeline::new(W as u32, H as u32, Background::Blur { strength: 60 }).expect("pipeline");
        pipeline.set_level(level);
        let mut buffer = frame();
        let mut run = |i: u64, segmenter: &mut Marked| {
            pipeline
                .process(
                    Frame::nv12(&mut buffer, W as u32, H as u32),
                    Duration::from_millis(33 * i),
                    segmenter,
                )
                .expect("process");
        };
        for i in 0..3 {
            run(i, &mut segmenter);
        }
        segmenter.runs = 0;
        MODEL_ALLOCATIONS.store(0, Ordering::Relaxed);
        MODEL_BYTES.store(0, Ordering::Relaxed);
        OTHER_ALLOCATIONS.store(0, Ordering::Relaxed);
        COUNTING.store(true, Ordering::Relaxed);
        for i in 3..13 {
            run(i, &mut segmenter);
        }
        COUNTING.store(false, Ordering::Relaxed);

        let runs = segmenter.runs;
        assert!(runs > 0, "{shape:?}: the model did not run");
        let allocations = MODEL_ALLOCATIONS.load(Ordering::Relaxed) / runs;
        let bytes = MODEL_BYTES.load(Ordering::Relaxed) / runs;
        println!("{shape:?}: {allocations} allocations, {bytes} bytes per inference");
        assert_eq!(
            OTHER_ALLOCATIONS.load(Ordering::Relaxed),
            0,
            "{shape:?}: the frame allocated outside the inference"
        );
        assert!(
            allocations <= MAX_ALLOCATIONS,
            "{shape:?}: {allocations} allocations per inference"
        );
        assert!(bytes <= MAX_BYTES, "{shape:?}: {bytes} bytes per inference");
    }
}
