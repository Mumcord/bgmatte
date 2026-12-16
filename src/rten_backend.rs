//! The bundled MediaPipe Selfie Segmenter run by RTen, a pure-Rust inference engine (feature
//! `rten`).

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use ::rten::{Model, ModelOptions, NodeId, RunOptions, ThreadPool};
use rten_tensor::TensorView;

use crate::Error;
use crate::segmenter::{ModelShape, Segmenter};

/// More threads gain little at these input sizes and take cores from capture and encoding.
const MAX_DEFAULT_THREADS: usize = 4;

/// The threads RTen runs the models on, owned by bgmatte and never shared with other work.
///
/// The models never run on the caller's thread: [`RtenSegmenter::segment`] hands the work to
/// these threads and waits for it. Share one pool between the segmenters of one camera (as
/// [`Effects`](crate::Effects) does); the threads end when the last segmenter using the pool is
/// dropped.
///
/// Worker threads look for new work for a short while after each inference before they go to
/// sleep, as Rayon's threads do. Should the operating system refuse to start the threads, RTen
/// falls back to running the models on the calling thread.
#[derive(Clone)]
pub struct RtenThreadPool {
    pool: Arc<ThreadPool>,
    threads: NonZeroUsize,
}

impl std::fmt::Debug for RtenThreadPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RtenThreadPool")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

impl RtenThreadPool {
    /// A pool of `threads` threads, named `rten-0`, `rten-1`, …
    pub fn new(threads: NonZeroUsize) -> Self {
        Self {
            pool: Arc::new(ThreadPool::with_num_threads(threads.get())),
            threads,
        }
    }

    /// The default thread count: the number of CPU threads available to the process, at most 4.
    pub fn default_threads() -> NonZeroUsize {
        let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        NonZeroUsize::new(available.clamp(1, MAX_DEFAULT_THREADS)).unwrap_or(NonZeroUsize::MIN)
    }

    /// The number of threads in this pool.
    pub fn threads(&self) -> NonZeroUsize {
        self.threads
    }
}

impl Default for RtenThreadPool {
    /// A pool of [`default_threads`](Self::default_threads) threads.
    fn default() -> Self {
        Self::new(Self::default_threads())
    }
}

/// The bundled Selfie Segmenter run by [RTen](https://github.com/robertknight/rten) on the CPU.
///
/// Pure Rust: nothing has to be installed or loaded at run time, so it is always available.
/// The models run on the threads of an [`RtenThreadPool`].
///
/// # Allocation
///
/// This is the one exception to the crate's rule that a warmed-up frame allocates nothing.
/// RTen 0.28 creates its buffer pool afresh on every run, so each inference allocates the
/// model's intermediate tensors and its output, partly on the pool's threads, and frees them
/// all before [`segment`](Segmenter::segment) returns; nothing is kept from one inference to
/// the next. Measured with the bench example on Linux x86-64: about 400 allocations per
/// inference, 4.2 MiB in total for the square model and 2.4 MiB for the landscape model. The
/// rest of the frame (colour conversion, mask refinement, smoothing, blur, blend) still
/// allocates nothing. `cargo run --release --example bench --features rten` prints the numbers
/// for your machine.
pub struct RtenSegmenter {
    shape: ModelShape,
    model: Model,
    input: NodeId,
    output: NodeId,
    pool: RtenThreadPool,
}

impl std::fmt::Debug for RtenSegmenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RtenSegmenter")
            .field("shape", &self.shape)
            .field("threads", &self.pool.threads)
            .finish_non_exhaustive()
    }
}

impl RtenSegmenter {
    /// Loads the model of `shape`, to run on the threads of `pool`.
    ///
    /// # Errors
    ///
    /// [`Error::Model`] when the model can't be loaded.
    pub fn new(shape: ModelShape, pool: &RtenThreadPool) -> Result<Self, Error> {
        let model = ModelOptions::with_all_ops()
            .load_static_slice(shape.model())
            .map_err(|err| Error::Model(err.to_string()))?;
        let input = model
            .node_id("pixel_values")
            .map_err(|err| Error::Model(err.to_string()))?;
        let output = model
            .node_id("alphas")
            .map_err(|err| Error::Model(err.to_string()))?;
        Ok(Self {
            shape,
            model,
            input,
            output,
            pool: pool.clone(),
        })
    }

    /// The pool this segmenter runs on.
    pub fn thread_pool(&self) -> &RtenThreadPool {
        &self.pool
    }
}

impl Segmenter for RtenSegmenter {
    fn shape(&self) -> ModelShape {
        self.shape
    }

    fn segment(
        &mut self,
        rgb: &[f32],
        _timestamp: Duration,
        mask: &mut [f32],
    ) -> Result<(), Error> {
        let (w, h) = self.shape.size();
        if rgb.len() != 3 * w * h {
            return Err(Error::Model(format!("unexpected input size {}", rgb.len())));
        }
        let input = TensorView::from_data(&[1, 3, h, w], rgb);
        let options = RunOptions::default().with_thread_pool(Some(self.pool.pool.clone()));
        let [alphas] = self
            .model
            .run_n(
                vec![(self.input, input.into())],
                [self.output],
                Some(options),
            )
            .map_err(|err| Error::Model(err.to_string()))?;
        let alphas = alphas
            .as_tensor_view::<f32>()
            .ok_or_else(|| Error::Model("the mask is not a float tensor".to_owned()))?;
        let alphas = alphas
            .data()
            .ok_or_else(|| Error::Model("the mask is not contiguous".to_owned()))?;
        if alphas.len() != mask.len() {
            return Err(Error::Model(format!(
                "unexpected mask size {}",
                alphas.len()
            )));
        }
        mask.copy_from_slice(alphas);
        Ok(())
    }
}
