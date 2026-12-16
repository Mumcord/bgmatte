//! RTen and ONNX Runtime give the same masks for the bundled models. Ignored by default because
//! ONNX Runtime is needed: set `ORT_DYLIB_PATH` and run `cargo test --features rten --
//! --include-ignored` (CI does).

mod common;

use std::time::Duration;

use bgmatte::{
    Background, Error, Frame, Level, ModelShape, OnnxSegmenter, Pipeline, RtenSegmenter,
    RtenThreadPool, Segmenter,
};
use common::{H, RectSegmenter, W, frame, rgba_frame};

/// Largest difference allowed between the two engines' masks (values are 0..=1).
const TOLERANCE: f32 = 1e-4;

/// Keeps the model input the pipeline prepares and answers with the rectangle mask.
struct Recorder {
    inner: RectSegmenter,
    input: Vec<f32>,
}

impl Segmenter for Recorder {
    fn shape(&self) -> ModelShape {
        self.inner.shape()
    }

    fn segment(&mut self, rgb: &[f32], timestamp: Duration, mask: &mut [f32]) -> Result<(), Error> {
        self.input = rgb.to_vec();
        self.inner.segment(rgb, timestamp, mask)
    }
}

/// The model inputs of the test frames (NV12 and RGBA) as the pipeline makes them, and a
/// noise picture.
fn inputs(shape: ModelShape) -> Vec<(&'static str, Vec<f32>)> {
    let level = match shape {
        ModelShape::Square => Level::Full,
        ModelShape::Landscape => Level::Light,
    };
    let mut recorded = Vec::new();
    for (name, mut buffer, rgba) in [
        ("NV12 frame", frame(), false),
        ("RGBA frame", rgba_frame(), true),
    ] {
        let mut pipeline =
            Pipeline::new(W as u32, H as u32, Background::Blur { strength: 60 }).expect("pipeline");
        pipeline.set_level(level);
        let mut recorder = Recorder {
            inner: RectSegmenter(shape),
            input: Vec::new(),
        };
        let frame = if rgba {
            Frame::rgba(&mut buffer, W as u32, H as u32)
        } else {
            Frame::nv12(&mut buffer, W as u32, H as u32)
        };
        pipeline
            .process(frame, Duration::ZERO, &mut recorder)
            .expect("process");
        assert!(!recorder.input.is_empty(), "{name}: the model was not run");
        recorded.push((name, recorder.input));
    }
    let (w, h) = shape.size();
    let mut state = 0x2545_f491_u32;
    let noise = (0..3 * w * h)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1 << 24) as f32
        })
        .collect();
    recorded.push(("noise", noise));
    recorded
}

#[test]
#[ignore = "needs ONNX Runtime (ORT_DYLIB_PATH)"]
fn rten_masks_match_onnx_runtime() {
    if let Err(err) = bgmatte::availability() {
        panic!("set ORT_DYLIB_PATH to ONNX Runtime 1.23 or newer: {err}");
    }
    let pool = RtenThreadPool::default();
    for shape in [ModelShape::Square, ModelShape::Landscape] {
        let mut onnx = OnnxSegmenter::new(shape).expect("ONNX Runtime model");
        let mut rten = RtenSegmenter::new(shape, &pool).expect("RTen model");
        let (w, h) = shape.size();
        for (name, input) in inputs(shape) {
            let mut expected = vec![0.0f32; w * h];
            let mut actual = vec![0.0f32; w * h];
            onnx.segment(&input, Duration::ZERO, &mut expected)
                .expect("ONNX Runtime");
            rten.segment(&input, Duration::ZERO, &mut actual)
                .expect("RTen");
            let max = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("{shape:?}, {name}: largest mask difference {max:e}");
            assert!(max <= TOLERANCE, "{shape:?}, {name}: masks differ by {max}");
        }
    }
}
