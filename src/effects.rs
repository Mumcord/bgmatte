//! The complete effect for one camera: pipeline, models and quality level in one type.

use std::time::{Duration, Instant};

use crate::Error;
use crate::background::Background;
use crate::color::YuvEncoding;
use crate::frame::Frame;
use crate::level::{Level, LevelController, Load, Quality};
use crate::pipeline::Pipeline;
use crate::segmenter::{ModelShape, Segmenter};

type SegmenterFactory = Box<dyn FnMut(ModelShape) -> Result<Box<dyn Segmenter>, Error> + Send>;

/// Settings for [`Effects`].
#[derive(Debug, Clone)]
pub struct Config {
    /// Frame rate of the camera; sets the time budget per frame.
    pub fps: u32,
    /// The quality setting.
    pub quality: Quality,
    /// What goes behind the person.
    pub background: Background,
    /// Whether the machine runs on battery (Auto then stays at the light level).
    pub on_battery: bool,
}

impl Config {
    /// [`Quality::Auto`] on mains power.
    pub fn new(fps: u32, background: Background) -> Self {
        Self {
            fps,
            quality: Quality::Auto,
            background,
            on_battery: false,
        }
    }
}

/// The inference engine that runs the bundled models in [`Effects`].
///
/// Which variants exist depends on the Cargo features `onnx` and `rten`.
#[cfg(any(feature = "onnx", feature = "rten"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
    /// ONNX Runtime on one CPU thread ([`OnnxSegmenter`](crate::OnnxSegmenter)), loaded at run
    /// time from a library the application provides. Needs the feature `onnx`.
    #[cfg(feature = "onnx")]
    OnnxRuntime,
    /// RTen, pure Rust ([`RtenSegmenter`](crate::RtenSegmenter)), on a pool of `threads`
    /// threads owned by the effect. Needs the feature `rten`.
    #[cfg(feature = "rten")]
    Rten {
        /// Threads in the pool; [`Backend::rten`] uses
        /// [`RtenThreadPool::default_threads`](crate::RtenThreadPool::default_threads).
        threads: std::num::NonZeroUsize,
    },
}

#[cfg(any(feature = "onnx", feature = "rten"))]
impl Backend {
    /// RTen with the default thread count (the CPU threads available, at most 4).
    #[cfg(feature = "rten")]
    pub fn rten() -> Self {
        Self::Rten {
            threads: crate::RtenThreadPool::default_threads(),
        }
    }
}

#[cfg(any(feature = "onnx", feature = "rten"))]
impl Default for Backend {
    /// ONNX Runtime with the feature `onnx`, otherwise RTen with the default thread count.
    fn default() -> Self {
        #[cfg(feature = "onnx")]
        return Self::OnnxRuntime;
        #[cfg(not(feature = "onnx"))]
        return Self::rten();
    }
}

/// What the effect is doing, for example to show next to a camera preview.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    /// The running level; `None` while no effect runs (background None, or unavailable).
    pub level: Option<Level>,
    /// How much of the frame budget the effect uses.
    pub load: Load,
    /// Median effect time per frame over the last frames.
    pub median: Duration,
    /// The effect can't even hold 15 fps on this machine.
    pub too_busy: bool,
    /// Why the effect is off on this machine, when ONNX Runtime is unavailable.
    pub unavailable: Option<String>,
    /// Frames the effect was applied to so far.
    pub frames: u64,
}

/// The background effect for one camera, frame in, frame out.
///
/// Creates the models when they are first needed, follows the [`Quality`] setting with a
/// [`LevelController`], and makes a new [`Pipeline`] when the frame size or the
/// [`YuvEncoding`] changes. Processing
/// a frame allocates nothing once both are set up, apart from what the segmenter does (RTen
/// allocates during each inference, see `RtenSegmenter`).
///
/// It runs on the caller's thread; with the RTen backend the model itself runs on the
/// effect's own thread pool while the caller waits. A camera pipeline usually runs it on a
/// thread of its own between capture and encoder, and drops frames that arrive while one is
/// still being processed.
pub struct Effects {
    fps: u32,
    quality: Quality,
    background: Background,
    on_battery: bool,
    encoding: YuvEncoding,
    controller: LevelController,
    pipeline: Option<Pipeline>,
    full: Option<Box<dyn Segmenter>>,
    light: Option<Box<dyn Segmenter>>,
    segmenters: SegmenterFactory,
    unavailable: Option<String>,
    frames: u64,
}

impl std::fmt::Debug for Effects {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Effects")
            .field("quality", &self.quality)
            .field("background", &self.background)
            .field("encoding", &self.encoding)
            .field("controller", &self.controller)
            .field("unavailable", &self.unavailable)
            .finish_non_exhaustive()
    }
}

impl Effects {
    /// The effect with the bundled models, run by the default [`Backend`]: ONNX Runtime with
    /// the feature `onnx`, otherwise RTen with the feature `rten`. ONNX Runtime is loaded when
    /// the first frame needs a model (see [`init_runtime`]). Needs the
    /// feature `onnx` or `rten`.
    #[cfg_attr(
        feature = "onnx",
        doc = "",
        doc = "[`init_runtime`]: crate::init_runtime"
    )]
    #[cfg_attr(
        not(feature = "onnx"),
        doc = "",
        doc = "[`init_runtime`]: https://docs.rs/bgmatte/latest/bgmatte/fn.init_runtime.html"
    )]
    #[cfg(any(feature = "onnx", feature = "rten"))]
    pub fn new(config: Config) -> Self {
        Self::with_backend(config, Backend::default())
    }

    /// The effect with the bundled models, run by `backend`. Use it to pick RTen when both
    /// features are on, or to set RTen's thread count.
    #[cfg(any(feature = "onnx", feature = "rten"))]
    pub fn with_backend(config: Config, backend: Backend) -> Self {
        match backend {
            #[cfg(feature = "onnx")]
            Backend::OnnxRuntime => Self::with_segmenters(config, |shape| {
                Ok(Box::new(crate::OnnxSegmenter::new(shape)?) as Box<dyn Segmenter>)
            }),
            #[cfg(feature = "rten")]
            Backend::Rten { threads } => {
                // One pool for both models, started when the first model is needed.
                let mut pool: Option<crate::RtenThreadPool> = None;
                Self::with_segmenters(config, move |shape| {
                    let pool = pool.get_or_insert_with(|| crate::RtenThreadPool::new(threads));
                    Ok(Box::new(crate::RtenSegmenter::new(shape, pool)?) as Box<dyn Segmenter>)
                })
            }
        }
    }

    /// The effect with segmenters made by `segmenters`, called once per [`ModelShape`] when
    /// it is first needed. Returning [`Error::Unavailable`] turns the effect off for good (see
    /// [`Stats::unavailable`]); other errors are returned from [`process`](Self::process) and
    /// tried again on the next frame.
    pub fn with_segmenters(
        config: Config,
        segmenters: impl FnMut(ModelShape) -> Result<Box<dyn Segmenter>, Error> + Send + 'static,
    ) -> Self {
        Self {
            fps: config.fps,
            quality: config.quality,
            background: config.background,
            on_battery: config.on_battery,
            encoding: YuvEncoding::Bt601Limited,
            controller: LevelController::new(config.quality, config.fps, config.on_battery),
            pipeline: None,
            full: None,
            light: None,
            segmenters: Box::new(segmenters),
            unavailable: None,
            frames: 0,
        }
    }

    /// Changes the background; takes effect with the next frame. An image is scaled to the
    /// frame here, not per frame.
    pub fn set_background(&mut self, background: Background) {
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.set_background(background.clone());
        }
        self.background = background;
    }

    /// Changes the quality setting; Auto measures again.
    pub fn set_quality(&mut self, quality: Quality) {
        self.quality = quality;
        self.controller = LevelController::new(quality, self.fps, self.on_battery);
    }

    /// Tells the effect whether the machine runs on battery. Reading the power state can be
    /// slow, so it is left to the caller (every few seconds is enough).
    pub fn set_on_battery(&mut self, on_battery: bool) {
        self.on_battery = on_battery;
    }

    /// How NV12 frames encode their colours; [`YuvEncoding::Bt601Limited`] until
    /// [`set_encoding`](Self::set_encoding) is called.
    pub fn encoding(&self) -> YuvEncoding {
        self.encoding
    }

    /// Tells the effect how the following NV12 frames encode their colours, for example once
    /// the camera format is negotiated or after a camera switch. The model input, the
    /// background image and the conversion of RGB(A) frames then use this matrix and range
    /// (see [`Pipeline::with_encoding`]).
    ///
    /// A different encoding makes a new pipeline with the next frame, which also starts the
    /// temporal history afresh; the same encoding again changes nothing.
    pub fn set_encoding(&mut self, encoding: YuvEncoding) {
        self.encoding = encoding;
    }

    /// Discards the temporal smoothing and runs the model on the next frame, for
    /// discontinuities such as a camera switch or a jump in the timestamps (see
    /// [`Pipeline::reset_history`]). Level, background and encoding stay.
    pub fn reset_history(&mut self) {
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.reset_history();
        }
    }

    /// Applies the effect to `frame` in place. `timestamp` is the frame's capture time.
    ///
    /// With [`Background::None`], or once ONNX Runtime turned out to be unavailable, frames
    /// pass unchanged and `Ok` is returned.
    ///
    /// # Errors
    ///
    /// The frame is left unchanged on every error:
    /// - [`Error::UnsupportedSize`] for frame sizes the pipeline can't handle;
    /// - [`Error::Unavailable`] once, when the model can't be created because ONNX Runtime is
    ///   missing (afterwards see [`Stats::unavailable`]);
    /// - [`Error::Model`] or [`Error::FrameSize`] for a failed frame.
    pub fn process(&mut self, frame: Frame<'_>, timestamp: Duration) -> Result<(), Error> {
        if self.background.is_none() || self.unavailable.is_some() {
            return Ok(());
        }
        let size = (frame.width(), frame.height());
        let level = self.controller.level();
        let pipeline = match &mut self.pipeline {
            Some(pipeline) if pipeline.size() == size && pipeline.encoding() == self.encoding => {
                pipeline
            }
            slot => {
                let mut pipeline = Pipeline::with_encoding(
                    size.0,
                    size.1,
                    self.background.clone(),
                    self.encoding,
                )?;
                pipeline.set_level(level);
                slot.insert(pipeline)
            }
        };
        let (slot, shape) = match level {
            Level::Full => (&mut self.full, ModelShape::Square),
            Level::Light => (&mut self.light, ModelShape::Landscape),
        };
        let segmenter = match slot {
            Some(segmenter) => segmenter,
            None => match (self.segmenters)(shape) {
                Ok(segmenter) => slot.insert(segmenter),
                Err(Error::Unavailable(reason)) => {
                    log::warn!("background effects unavailable: {reason}");
                    self.unavailable = Some(reason.clone());
                    return Err(Error::Unavailable(reason));
                }
                Err(err) => return Err(err),
            },
        };
        let started = Instant::now();
        pipeline.process(frame, timestamp, segmenter.as_mut())?;
        let elapsed = started.elapsed();
        self.frames += 1;
        if let Some(level) = self
            .controller
            .record(Instant::now(), elapsed, self.on_battery)
        {
            log::info!("background effect level changed to {level:?}");
            pipeline.set_level(level);
        }
        Ok(())
    }

    /// What the effect is doing now.
    pub fn stats(&self) -> Stats {
        let running = !self.background.is_none() && self.unavailable.is_none();
        Stats {
            level: running.then(|| self.controller.level()),
            load: if running {
                self.controller.load()
            } else {
                Load::Low
            },
            median: self.controller.median(),
            too_busy: running && self.controller.too_busy(),
            unavailable: self.unavailable.clone(),
            frames: self.frames,
        }
    }
}
