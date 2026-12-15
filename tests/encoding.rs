//! NV12 frames in the four YUV encodings: the model sees the frame's real colours, and a
//! background image is encoded with the frame's matrix and range.

use std::sync::Arc;
use std::time::Duration;

use bgmatte::{
    Background, BackgroundImage, Error, Frame, ModelShape, Pipeline, Segmenter, YuvEncoding,
};

const W: usize = 160;
const H: usize = 96;

/// Each encoding with pure red and pure green as Y, U, V (ITU-T H.273, rounded).
const CASES: [(YuvEncoding, [u8; 3], [u8; 3]); 4] = [
    (YuvEncoding::Bt601Limited, [81, 90, 240], [145, 54, 34]),
    (YuvEncoding::Bt601Full, [76, 85, 255], [150, 44, 21]),
    (YuvEncoding::Bt709Limited, [63, 102, 240], [173, 42, 26]),
    (YuvEncoding::Bt709Full, [54, 99, 255], [182, 30, 12]),
];

/// Remembers the model input and sees no person anywhere.
struct Recording {
    input: Vec<f32>,
}

impl Segmenter for Recording {
    fn shape(&self) -> ModelShape {
        ModelShape::Square
    }

    fn segment(&mut self, rgb: &[f32], _: Duration, mask: &mut [f32]) -> Result<(), Error> {
        self.input = rgb.to_vec();
        mask.fill(0.0);
        Ok(())
    }
}

fn solid_nv12([y, u, v]: [u8; 3]) -> Vec<u8> {
    let mut nv12 = vec![y; W * H];
    nv12.extend([u, v].repeat(W * H / 4));
    nv12
}

fn process(pipeline: &mut Pipeline, nv12: &mut [u8]) -> Recording {
    let mut segmenter = Recording { input: Vec::new() };
    pipeline
        .process(
            Frame::nv12(nv12, W as u32, H as u32),
            Duration::ZERO,
            &mut segmenter,
        )
        .expect("process");
    segmenter
}

#[test]
fn the_default_is_bt601_limited_range() {
    let pipeline = Pipeline::new(W as u32, H as u32, Background::None).expect("pipeline");
    assert_eq!(pipeline.encoding(), YuvEncoding::Bt601Limited);
}

#[test]
fn the_model_sees_red_in_every_encoding() {
    for (encoding, red, _) in CASES {
        let mut pipeline = Pipeline::with_encoding(
            W as u32,
            H as u32,
            Background::Blur { strength: 50 },
            encoding,
        )
        .expect("pipeline");
        assert_eq!(pipeline.encoding(), encoding);
        let input = process(&mut pipeline, &mut solid_nv12(red)).input;
        let n = input.len() / 3;
        for (channel, expected) in [(0, 1.0), (1, 0.0), (2, 0.0)] {
            for &value in &input[channel * n..(channel + 1) * n] {
                assert!(
                    (value - expected).abs() < 0.02,
                    "{encoding:?}: channel {channel} is {value}, not {expected}"
                );
            }
        }
    }
}

#[test]
fn a_green_background_is_encoded_like_the_frame() {
    let green = image::RgbImage::from_pixel(64, 64, image::Rgb([0, 255, 0]));
    let green = Background::Image(Arc::new(BackgroundImage::from_rgb(green)));
    for (encoding, red, [y, u, v]) in CASES {
        let mut pipeline =
            Pipeline::with_encoding(W as u32, H as u32, green.clone(), encoding).expect("pipeline");
        let mut nv12 = solid_nv12(red);
        process(&mut pipeline, &mut nv12);
        let (luma, chroma) = nv12.split_at(W * H);
        assert!(luma.iter().all(|&value| value == y), "{encoding:?}: Y");
        for pair in chroma.as_chunks::<2>().0 {
            assert_eq!(*pair, [u, v], "{encoding:?}: U and V");
        }
    }
}
