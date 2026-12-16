# bgmatte

Realtime background blur and background replacement for camera pictures in Rust.

- **Person segmentation** with the MediaPipe Selfie Segmenter, run on the CPU by ONNX Runtime or, with the feature `rten`, by the pure-Rust engine [RTen](https://github.com/robertknight/rten). Both models are bundled; nothing is downloaded at build or run time.
- **Clean edges:** a guided filter snaps the mask to hair and shoulders in the full-resolution picture, and motion-weighted temporal smoothing removes flicker without ghosting.
- **Effects:** background blur (adjustable strength) and background images, with a light wrap that lets the background's colour touch the person's edge.
- **Quality levels** Auto, Best and Light. Auto measures what the machine can do and steps down when it falls behind or runs on battery.
- **Frame in, frame out:** NV12 (in place, no conversion), RGB or RGBA. Once warmed up, processing a frame allocates nothing (with RTen, the inference itself does, see [RTen](#rten-pure-rust)).

About 8 ms per 720p frame at the full level and under 5 ms at the light level on one CPU core (see [Performance](#performance)).

Licence: `MIT OR Apache-2.0`. Minimum Rust version: 1.92 (1.94 with the feature `rten`).

> **Status: 0.4, best effort.** Extracted from [Mumcord](https://github.com/Mumcord/mumcord), where it runs in camera calls. It was measured on few machines; reports are welcome, see [Support](#support).

## Quick start

```toml
[dependencies]
bgmatte = "0.4"
```

bgmatte needs ONNX Runtime at run time, see [ONNX Runtime](#onnx-runtime), or the feature `rten` instead, see [RTen](#rten-pure-rust). Blur the background of every camera frame:

```rust
use std::time::Duration;
use bgmatte::{Background, Config, Effects, Frame};

fn main() -> Result<(), bgmatte::Error> {
    // Optional: without this, ORT_DYLIB_PATH or the system's library search path is used.
    bgmatte::init_runtime("/opt/onnxruntime/lib/libonnxruntime.so.1.23.2")?;

    let mut effects = Effects::new(Config::new(30, Background::Blur { strength: 60 }));
    let (width, height) = (1280, 720);
    let mut rgba = vec![0u8; width * height * 4];
    // For each camera frame, in order:
    effects.process(Frame::rgba(&mut rgba, width as u32, height as u32), Duration::from_millis(33))?;
    println!("{:?}", effects.stats());
    Ok(())
}
```

Replace the background with a picture instead:

```rust
use std::sync::Arc;
use bgmatte::{Background, BackgroundImage, Effects};

fn use_beach(effects: &mut Effects) -> Result<(), bgmatte::Error> {
    let beach = BackgroundImage::open("beach.jpg")?;
    effects.set_background(Background::Image(Arc::new(beach)));
    Ok(())
}
```

`Effects::set_background`, `set_quality`, `set_on_battery` and `set_encoding` change the effect while frames keep coming; `Effects::reset_history` starts the temporal smoothing afresh after a discontinuity such as a camera switch. `Effects::stats` reports the running level, the load, the median time per frame, whether the machine is too busy for 15 fps, and why the effect is off if ONNX Runtime is missing.

Two examples in `examples/` show complete programs:

- `cargo run --release --example replace_background -- photo.jpg out.png blur=80` blurs the background of a photo; pass an image file instead of `blur=80` to replace it. Needs ONNX Runtime (`ORT_DYLIB_PATH`).
- `cargo run --release --example bench --features rten -- [photo]` measures the time per 720p frame for each level and background, with every backend that is built in (ONNX Runtime when `ORT_DYLIB_PATH` points at it, and RTen), and the allocations per inference.

The API documentation (`cargo doc --open`) covers the rest.

### Building blocks

`Effects` is made of parts you can use directly: a `Pipeline` per frame size that does the work on one frame, a `Segmenter` per `ModelShape` (`OnnxSegmenter`, `RtenSegmenter`, or your own implementation, for example a recorded mask in tests), and a `LevelController` that turns measured frame times into a `Level`. `Effects::with_segmenters` keeps the level logic but takes your segmenters.

### Without ONNX Runtime

The bundled models sit behind the Cargo feature `onnx`, which is on by default. When you bring your own `Segmenter` (another inference backend, or known masks), turn it off:

```toml
[dependencies]
bgmatte = { version = "0.4", default-features = false }
```

`Pipeline`, `Effects::with_segmenters`, `Segmenter`, `ModelShape`, `Background` and `BackgroundImage`, frames and the quality controller (`Quality`, `Level`, `LevelController`) stay. `OnnxSegmenter`, `init_runtime` and `availability` go away, and the `ort` bindings are not built in. Without `rten` either, `Effects::new` and `Backend` go away too and the two bundled models (about 0.9 MB) are left out.

### RTen (pure Rust)

The feature `rten` runs the same two bundled models with [RTen](https://github.com/robertknight/rten) 0.28, an inference engine written in Rust (`MIT OR Apache-2.0`). Nothing has to be installed, shipped or loaded at run time, so the effect is always available. It needs Rust 1.94.

```toml
[dependencies]
bgmatte = { version = "0.4", default-features = false, features = ["rten"] }
```

- **Which engine `Effects` uses:** with `rten` on and `onnx` off, `Effects::new` uses RTen. With both on, `Effects::new` uses ONNX Runtime; choose RTen with `Effects::with_backend(config, Backend::rten())`.
- **Threads:** the models run on a pool of threads owned by the effect (`rten-0`, `rten-1`, …), never on the caller's thread and never on a pool shared with other work; the caller waits for the result. The default is as many threads as the CPU has, at most 4. Pick another number with `Backend::Rten { threads }`, or share an `RtenThreadPool` between your own `RtenSegmenter`s.
- **Allocation:** RTen 0.28 allocates the model's intermediate tensors and its output on every inference and frees them before the inference returns; nothing is kept between frames. Measured on Linux x86-64: about 400 allocations, 4.2 MiB in total for the square model and 2.4 MiB for the landscape model, per inference. The rest of the frame still allocates nothing. The bench example prints the numbers for your machine.
- **Same masks:** RTen's masks differ from ONNX Runtime's by at most 3.5e-5 (on a 0 to 1 scale) on the test pictures; CI checks both models against a tolerance of 1e-4.

The examples and the bench need ONNX Runtime or `rten`.

## Frames

| Format | Layout | How it is processed |
| --- | --- | --- |
| NV12 | Y plane, then interleaved U/V at half resolution, BT.601 limited range by default | In place |
| RGB | 3 bytes per pixel | Converted to NV12, processed, changed pixels converted back |
| RGBA | 4 bytes per pixel | Like RGB; alpha is left untouched |

Rows must be tightly packed. Both sides must be at least 64 pixels and divisible by 8. Pixels the effect does not change (the person) keep their exact values in every format.

NV12 frames in BT.709 or in full range don't need converting: tell `Effects` the encoding once the camera format is known, and again when it changes (for example after a camera switch):

```rust
use bgmatte::{Effects, YuvEncoding};

fn camera_negotiated(effects: &mut Effects, bt709: bool, full_range: bool) {
    effects.set_encoding(match (bt709, full_range) {
        (false, false) => YuvEncoding::Bt601Limited,
        (false, true) => YuvEncoding::Bt601Full,
        (true, false) => YuvEncoding::Bt709Limited,
        (true, true) => YuvEncoding::Bt709Full,
    });
}
```

The effect then works on the frame's own planes, the model gets the right RGB and background images are encoded with the same matrix and range. A new encoding takes effect with the next frame and starts the temporal history afresh. Transfer function and colour primaries are not converted. Without `set_encoding`, frames are read as BT.601 limited range. Using the `Pipeline` directly, make it with `Pipeline::with_encoding(width, height, background, encoding)`; `Pipeline::new` uses BT.601 limited range.

Feed the frames of one camera in order with their capture timestamps: the temporal smoothing keeps history from frame to frame, and the light level runs the model at 15 fps and reuses its mask in between.

## Quality levels

| Setting | Behaviour |
| --- | --- |
| `Quality::Best` | Always the full level: square model on every frame, guided-filter edges, light wrap for images, finer blur. |
| `Quality::Light` | Always the light level: landscape model at 15 fps, simpler edges, coarser blur. About half the work. |
| `Quality::Auto` | Measures the full level on the first frames and keeps it if it fits 60 % of the frame interval. Steps down after 3 s over budget or on battery, and back up after 30 s under budget on mains power. |

## ONNX Runtime

bgmatte does not ship ONNX Runtime and never downloads it. Your application provides the library and bgmatte loads it at run time (the `load-dynamic` mode of the [`ort`](https://crates.io/crates/ort) crate), so a program still starts without it: the effects then report `Error::Unavailable` with the reason, and frames pass unchanged.

- **Version:** 1.23 or newer. Tested with **1.23.2**, the last release with an Intel macOS build.
- **Where to get it:** the official CPU builds from [Microsoft's ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2), for example `onnxruntime-linux-x64-1.23.2.tgz`, `onnxruntime-win-x64-1.23.2.zip` or `onnxruntime-osx-arm64-1.23.2.tgz`. The library is in the archive's `lib/` folder. ONNX Runtime is MIT-licensed; ship its licence with your application.
- **How bgmatte finds it**, in this order:
  1. `bgmatte::init_runtime(path)` with the library's path, for example next to your executable. Call it before the first frame.
  2. The environment variable `ORT_DYLIB_PATH`.
  3. The platform's library name (`onnxruntime.dll`, `libonnxruntime.so`, `libonnxruntime.dylib`) on the system's library search path.

ONNX Runtime is loaded once per process; the first attempt decides. `bgmatte::availability()` tells you whether it worked and why not.

The models run on one CPU thread with spinning worker threads switched off, to leave room for capture and encoding.

## Models and licences

The two bundled models are the [MediaPipe Selfie Segmenter](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) by Google, in the ONNX conversions of the [ONNX Community](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation):

| Model | Input | Used at | Licence |
| --- | --- | --- | --- |
| Selfie Segmenter (square) | 256×256 | Full level | Apache-2.0 |
| Selfie Segmenter (landscape) | 256×144 | Light level | Apache-2.0 |

The model card ([PDF](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Selfie%20Segmentation.pdf)) states the Apache License 2.0 and describes intended use and limitations: the models are made for one or two people close to the camera, as in video calls. Origin, revisions and checksums are in [models/README.md](models/README.md); attribution is in [NOTICE](NOTICE). Applications that ship bgmatte should ship the NOTICE file too.

## Performance

Median time per 1280×720 frame from `cargo run --release --example bench --features rten` on an AMD Ryzen 7 5800X3D, with ONNX Runtime 1.23.2 (one thread for the model) on Linux:

| Case | Median | Model share |
| --- | --- | --- |
| Full level, blur | 8.3 ms | 3.5 ms |
| Full level, image | 6.5 ms | 3.5 ms |
| Light level, blur | 4.7 ms | 0.8 ms |
| Light level, image | 2.9 ms | 0.8 ms |
| Full level, blur, RGBA frame | 16.3 ms | 3.5 ms |

The same with RTen 0.28 on 4 threads: model share 3.6 ms at the full level and 1.3 ms per frame (2.5 ms per inference, every second frame) at the light level, frames 9.0 ms (full, blur), 6.8 ms (full, image), 6.1 ms (light, blur) and 3.8 ms (light, image). Loading both models takes about 3 ms with RTen and 30 to 45 ms with ONNX Runtime. On one thread RTen needs about 10 ms per full-level inference, so ONNX Runtime is the lighter choice per core; RTen spares you shipping a 21 MB native library.

Most work happens at quarter resolution; only the final blend touches every pixel. RGB and RGBA frames cost more than NV12 because of the colour conversion in both directions.

## Limits

- CPU only. GPU execution providers of ONNX Runtime are not used yet.
- With RTen, each inference allocates (see [RTen](#rten-pure-rust)).
- Made for video calls: one or two people near the camera. Several people far from the camera, or no person at all, give weak masks.
- Frame sides must be divisible by 8; rows can't have padding.
- RGB and RGBA frames take about twice the time of NV12.

## Support

Best effort. Issues and pull requests are read, but there is no guaranteed response time. Timing reports from `cargo run --release --example bench` with your CPU and operating system are welcome in an issue.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT licence](LICENSE-MIT), at your option.

Contributions are accepted under `MIT OR Apache-2.0`, without additional terms.

The bundled models keep their own licence:

| Component | Licence |
| --- | --- |
| MediaPipe Selfie Segmenter models (`models/`) | Apache-2.0 |
| RTen (feature `rten`) | MIT OR Apache-2.0 |
