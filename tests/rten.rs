//! The bundled models through RTen. Unlike the ONNX Runtime tests these always run: RTen is
//! pure Rust and needs nothing at run time.

mod common;

use std::num::NonZeroUsize;
use std::time::Duration;

use bgmatte::{
    Backend, Background, Config, Effects, Frame, Level, ModelShape, Pipeline, Quality,
    RtenSegmenter, RtenThreadPool, Segmenter,
};
use common::{H, W, frame};

/// Mean absolute luma change over the bars left of the person.
fn background_change(original: &[u8], out: &[u8]) -> f64 {
    let points: Vec<usize> = (100..600)
        .step_by(7)
        .flat_map(|y| (8..300).step_by(5).map(move |x| y * W + x))
        .collect();
    let total: u64 = points
        .iter()
        .map(|&i| u64::from(out[i].abs_diff(original[i])))
        .sum();
    total as f64 / points.len() as f64
}

#[test]
fn the_models_run_and_change_the_background() {
    let pool = RtenThreadPool::new(NonZeroUsize::new(2).expect("non-zero"));
    for (shape, level) in [
        (ModelShape::Square, Level::Full),
        (ModelShape::Landscape, Level::Light),
    ] {
        let mut segmenter = RtenSegmenter::new(shape, &pool).expect("model loads");
        assert_eq!(segmenter.thread_pool().threads().get(), 2);
        let (mw, mh) = shape.size();
        let rgb = vec![0.5f32; 3 * mw * mh];
        let mut mask = vec![-1.0f32; mw * mh];
        segmenter
            .segment(&rgb, Duration::ZERO, &mut mask)
            .expect("segment");
        assert!(mask.iter().all(|v| (0.0..=1.0).contains(v)), "{shape:?}");

        let mut pipeline =
            Pipeline::new(W as u32, H as u32, Background::Blur { strength: 60 }).expect("pipeline");
        pipeline.set_level(level);
        let original = frame();
        let mut out = original.clone();
        pipeline
            .process(
                Frame::nv12(&mut out, W as u32, H as u32),
                Duration::ZERO,
                &mut segmenter,
            )
            .expect("process");
        let change = background_change(&original, &out);
        assert!(change > 2.0, "{shape:?}: background changed by {change}");
    }
}

#[test]
fn a_wrong_input_size_is_an_error_not_a_panic() {
    let mut segmenter =
        RtenSegmenter::new(ModelShape::Landscape, &RtenThreadPool::default()).expect("model");
    let mut mask = vec![0.0f32; 256 * 144];
    assert!(
        segmenter
            .segment(&[0.5; 10], Duration::ZERO, &mut mask)
            .is_err()
    );
}

#[test]
fn the_default_pool_has_one_to_four_threads() {
    let threads = RtenThreadPool::default_threads().get();
    assert!((1..=4).contains(&threads), "{threads}");
    assert_eq!(RtenThreadPool::default().threads().get(), threads);
    assert_eq!(
        Backend::rten(),
        Backend::Rten {
            threads: RtenThreadPool::default_threads()
        }
    );
}

#[test]
fn effects_run_both_models_with_rten() {
    let config = Config {
        quality: Quality::Best,
        ..Config::new(30, Background::Blur { strength: 60 })
    };
    let mut effects = Effects::with_backend(config, Backend::rten());
    let original = frame();
    let mut out = original.clone();
    for n in 0..3 {
        effects
            .process(
                Frame::nv12(&mut out, W as u32, H as u32),
                Duration::from_millis(33 * n),
            )
            .expect("full level");
    }
    assert!(background_change(&original, &out) > 2.0);
    effects.set_quality(Quality::Light);
    effects
        .process(
            Frame::nv12(&mut out, W as u32, H as u32),
            Duration::from_millis(99),
        )
        .expect("light level");
    let stats = effects.stats();
    assert_eq!(stats.level, Some(Level::Light));
    assert_eq!(stats.frames, 4);
    assert_eq!(stats.unavailable, None);
}

/// Without `onnx`, `Effects::new` runs the models with RTen and needs no ONNX Runtime.
#[cfg(not(feature = "onnx"))]
#[test]
fn effects_new_uses_rten_without_onnx() {
    assert_eq!(Backend::default(), Backend::rten());
    let mut effects = Effects::new(Config::new(30, Background::Blur { strength: 60 }));
    let mut out = frame();
    effects
        .process(Frame::nv12(&mut out, W as u32, H as u32), Duration::ZERO)
        .expect("process");
    assert_eq!(effects.stats().unavailable, None);
}
