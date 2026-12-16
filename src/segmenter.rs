//! The segmenter trait, so that the bundled models, other models and known masks all fit the
//! pipeline.

use std::time::Duration;

use crate::Error;

/// Which of the two bundled models to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelShape {
    /// 256×256 input, used at [`Level::Full`](crate::Level::Full).
    Square,
    /// 256×144 input, used at [`Level::Light`](crate::Level::Light).
    Landscape,
}

impl ModelShape {
    /// Input width and height in pixels.
    pub fn size(self) -> (usize, usize) {
        match self {
            Self::Square => (256, 256),
            Self::Landscape => (256, 144),
        }
    }

    /// The bundled ONNX file: square 256×256 for the full level, landscape 256×144 for the
    /// light level.
    #[cfg(any(feature = "onnx", feature = "rten"))]
    pub(crate) fn model(self) -> &'static [u8] {
        match self {
            Self::Square => include_bytes!("../models/selfie_segmenter_square.onnx"),
            Self::Landscape => include_bytes!("../models/selfie_segmenter_landscape.onnx"),
        }
    }
}

/// Produces a person mask from a small picture of the frame.
///
/// Implement it to use another model or a known mask (tests, recorded masks).
pub trait Segmenter: Send {
    /// The input size this segmenter expects.
    fn shape(&self) -> ModelShape;

    /// Writes the person mask for `rgb` into `mask`.
    ///
    /// `rgb` is planar (`3 × h × w`: all red values, then green, then blue) with values in
    /// `0.0..=1.0`, at the size of [`shape`](Self::shape). `mask` has `h × w` values to fill
    /// with `0.0` (background) … `1.0` (person). `timestamp` is the frame's timestamp, for
    /// segmenters that replay known masks.
    ///
    /// # Errors
    ///
    /// Any error; the frame is then left unchanged.
    fn segment(&mut self, rgb: &[f32], timestamp: Duration, mask: &mut [f32]) -> Result<(), Error>;
}
