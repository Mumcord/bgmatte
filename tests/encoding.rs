//! NV12 frames in the four YUV encodings, through `Pipeline` and `Effects`: the model sees the
//! frame's real colours, and a background image is encoded with the frame's matrix and range.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bgmatte::{
    Background, BackgroundImage, Config, Effects, Error, Frame, Level, ModelShape, Pipeline,
    Quality, Segmenter, YuvEncoding,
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

fn green_background() -> Background {
    let green = image::RgbImage::from_pixel(64, 64, image::Rgb([0, 255, 0]));
    Background::Image(Arc::new(BackgroundImage::from_rgb(green)))
}

fn assert_red_input(input: &[f32], context: &str) {
    let n = input.len() / 3;
    assert!(n > 0, "{context}: the model ran");
    for (channel, expected) in [(0, 1.0), (1, 0.0), (2, 0.0)] {
        for &value in &input[channel * n..(channel + 1) * n] {
            assert!(
                (value - expected).abs() < 0.02,
                "{context}: channel {channel} is {value}, not {expected}"
            );
        }
    }
}

fn assert_solid(nv12: &[u8], [y, u, v]: [u8; 3], context: &str) {
    let (luma, chroma) = nv12.split_at(W * H);
    assert!(luma.iter().all(|&value| value == y), "{context}: Y");
    for pair in chroma.as_chunks::<2>().0 {
        assert_eq!(*pair, [u, v], "{context}: U and V");
    }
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
        assert_red_input(&input, &format!("{encoding:?}"));
    }
}

#[test]
fn a_green_background_is_encoded_like_the_frame() {
    let green = green_background();
    for (encoding, red, green_yuv) in CASES {
        let mut pipeline =
            Pipeline::with_encoding(W as u32, H as u32, green.clone(), encoding).expect("pipeline");
        let mut nv12 = solid_nv12(red);
        process(&mut pipeline, &mut nv12);
        assert_solid(&nv12, green_yuv, &format!("{encoding:?}"));
    }
}

/// Vertical stripes, so a blur shows.
fn stripes() -> Vec<u8> {
    let mut nv12: Vec<u8> = (0..W * H)
        .map(|i| {
            if (i % W / 8).is_multiple_of(2) {
                40
            } else {
                200
            }
        })
        .collect();
    nv12.resize(W * H * 3 / 2, 128);
    nv12
}

/// Shares what the model was given and lets the test pick the mask.
#[derive(Clone)]
struct Shared {
    input: Arc<Mutex<Vec<f32>>>,
    mask: Arc<Mutex<f32>>,
}

impl Segmenter for Shared {
    fn shape(&self) -> ModelShape {
        ModelShape::Square
    }

    fn segment(&mut self, rgb: &[f32], _: Duration, mask: &mut [f32]) -> Result<(), Error> {
        *self.input.lock().expect("lock") = rgb.to_vec();
        mask.fill(*self.mask.lock().expect("lock"));
        Ok(())
    }
}

/// `Effects` at the full level with a [`Shared`] segmenter that sees no person.
fn effects(background: Background) -> (Effects, Shared) {
    let shared = Shared {
        input: Arc::default(),
        mask: Arc::default(),
    };
    let segmenter = shared.clone();
    let config = Config {
        quality: Quality::Best,
        ..Config::new(30, background)
    };
    let effects = Effects::with_segmenters(config, move |_| {
        Ok(Box::new(segmenter.clone()) as Box<dyn Segmenter>)
    });
    (effects, shared)
}

fn run(effects: &mut Effects, nv12: &mut [u8], n: u32) {
    effects
        .process(
            Frame::nv12(nv12, W as u32, H as u32),
            Duration::from_millis(33) * n,
        )
        .expect("process");
}

#[test]
fn effects_default_to_bt601_limited_range() {
    let (effects, _) = effects(Background::None);
    assert_eq!(effects.encoding(), YuvEncoding::Bt601Limited);
}

#[test]
fn effects_use_the_encoding_for_model_input_and_background() {
    for (encoding, red, green) in CASES {
        let (mut effects, shared) = effects(green_background());
        effects.set_encoding(encoding);
        assert_eq!(effects.encoding(), encoding);
        let mut nv12 = solid_nv12(red);
        run(&mut effects, &mut nv12, 0);
        assert_red_input(
            &shared.input.lock().expect("lock"),
            &format!("{encoding:?}"),
        );
        assert_solid(&nv12, green, &format!("{encoding:?}"));
    }
}

#[test]
fn switching_the_encoding_mid_stream_uses_the_new_matrix_without_old_history() {
    let (mut effects, shared) = effects(green_background());
    let [
        (first, first_red, _),
        ..,
        (second, second_red, second_green),
    ] = CASES;
    effects.set_encoding(first);
    // A person everywhere: the frames pass unchanged and the smoothed mask settles on 1.
    *shared.mask.lock().expect("lock") = 1.0;
    for n in 0..5 {
        let mut nv12 = solid_nv12(first_red);
        run(&mut effects, &mut nv12, n);
        assert_eq!(nv12, solid_nv12(first_red), "{first:?}: unchanged");
    }
    assert_red_input(&shared.input.lock().expect("lock"), &format!("{first:?}"));

    // Nobody any more: with the history of the old encoding the first frame would still be
    // a blend of the person and the background.
    *shared.mask.lock().expect("lock") = 0.0;
    effects.set_encoding(second);
    let mut nv12 = solid_nv12(second_red);
    run(&mut effects, &mut nv12, 5);
    assert_red_input(&shared.input.lock().expect("lock"), &format!("{second:?}"));
    assert_solid(&nv12, second_green, &format!("{second:?}"));
    assert_eq!(effects.encoding(), second);
}

#[test]
fn effects_reset_history_forces_a_fresh_unsmoothed_mask() {
    let (mut effects, shared) = effects(Background::Blur { strength: 80 });
    effects.set_quality(Quality::Light);
    let original = stripes();
    let render = |effects: &mut Effects| {
        let mut pixels = original.clone();
        // The same timestamp: the light level would reuse the last mask.
        run(effects, &mut pixels, 0);
        pixels
    };
    let blurred = render(&mut effects);
    assert_eq!(effects.stats().level, Some(Level::Light));
    assert!(blurred != original);
    *shared.mask.lock().expect("lock") = 1.0;
    assert!(render(&mut effects) == blurred, "the old mask is reused");
    effects.reset_history();
    assert!(
        render(&mut effects) == original,
        "the new mask applies at once"
    );
    assert_eq!(effects.encoding(), YuvEncoding::Bt601Limited);
}
