# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows [Semantic Versioning](https://semver.org/). Below 1.0, interface changes may happen in any release and are listed here.

## [Unreleased]

### Added

- The Cargo feature `rten` runs the bundled models with [RTen](https://github.com/robertknight/rten), a pure-Rust inference engine, so no ONNX Runtime has to be shipped or loaded: `RtenSegmenter` for both models, on an `RtenThreadPool` of its own (default up to 4 threads, never the caller's). `Effects::new` uses RTen when `rten` is on and `onnx` is off; `Effects::with_backend` and `Backend` choose explicitly. RTen allocates during each inference (about 4.2 MiB for the square and 2.4 MiB for the landscape model), the one exception to the allocation-free frame. The feature needs Rust 1.94. The bench example reports every backend that is built in (#15). Thanks to @chriexpe for the measurements and the approach.

## [0.4.0] - 2026-12-16

### Added

- `Effects::set_encoding` and `Effects::encoding` for NV12 frames in BT.709 or full range: set the `YuvEncoding` once the camera format is known and again when it changes. A new encoding takes effect with the next frame and starts the temporal history afresh; without it, `Effects` stays BT.601 limited range (#12).
- `Effects::reset_history` clears the temporal smoothing after discontinuities such as a camera switch, like `Pipeline::reset_history`.

## [0.3.0] - 2026-12-16

### Added

- Cargo feature `onnx`, on by default. With `default-features = false`, the `ort` bindings and the bundled models are left out of the build; `Pipeline`, `Effects::with_segmenters`, custom `Segmenter`s, background images and the quality controller keep working. `OnnxSegmenter`, `Effects::new`, `init_runtime` and `availability` need the feature. Thanks to @chriexpe for the idea (#5).
- `Pipeline::with_encoding` and `YuvEncoding` for NV12 frames in BT.601 or BT.709, each in limited or full range, without converting the frames. The model input and background images use the same matrix; `Pipeline::new` stays BT.601 limited range. Thanks to @chriexpe for the idea (#6).

## [0.2.0] - 2026-12-16

### Added

- `Pipeline::reset_history` clears temporal smoothing and inference timing after discontinuities. Thanks to @chriexpe for the contribution (#4).

### Changed

- Blur strength 0 now leaves the background sharp: the light blur fades in over the sharp picture up to strength 25, then gives way to the strong blur at 100. Before, 0 was already the light blur (about 6 px at 720p, twice that at the light level). Thanks to @chriexpe for the fix (#7).

## [0.1.0] - 2026-11-15

First release.

### Added

- Person segmentation with the MediaPipe Selfie Segmenter (square 256×256 and landscape 256×144), run by ONNX Runtime on the CPU (`OnnxSegmenter`). Both models are bundled in the crate under Apache-2.0; nothing is downloaded at build or run time.
- ONNX Runtime loaded at run time: `init_runtime` with an explicit path, otherwise `ORT_DYLIB_PATH` or the system's library search path; `availability` says why it is missing. Without it, effects are off and frames pass unchanged.
- `Pipeline`: edge refinement with a fast guided filter, motion-weighted temporal smoothing, background blur (strength 0–100) and background images with light wrap. No allocation per frame once warmed up.
- Frames as NV12 (processed in place), RGB and RGBA (`Frame`, `PixelFormat`); unchanged pixels keep their exact values.
- Quality levels Auto, Best and Light (`Quality`, `Level`) with the load monitor `LevelController`: Auto measures the full level on the first frames, steps down after 3 s over budget or on battery, and back up after 30 s under budget.
- `Effects`: the complete effect for one camera, frame in and frame out, with models created on demand, background and quality changes while running, and `Stats` (level, load, median time, too busy, unavailable reason). `Effects::with_segmenters` takes custom segmenters.
- `Segmenter` trait for own models or known masks.
- `BackgroundImage` decodes PNG, JPEG and WebP with size limits for untrusted files.
- Examples `replace_background` (blur or replace the background of a photo) and `bench` (time per 720p frame).

### Changed

- Extracted from the Mumcord `crates/effects` crate and relicensed under `MIT OR Apache-2.0`. Camera capture, the effects thread, settings and test hooks stayed in Mumcord.
- `Pipeline::process` takes a `Frame` instead of an NV12 slice, and `Pipeline::new` returns an error for unsupported frame sizes.
- The quality setting is `bgmatte::Quality` instead of Mumcord's settings type.
