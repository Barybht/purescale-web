# Architecture Overview

`purescale-web` runs all image analysis, filtering, batch export, and ONNX inference in the browser with no backend server.

## Pipeline Diagram

```text
User Image (PNG / JPEG / WebP / BMP / TIFF)
   |
   +-- Signal Diagnostics (src/dsp/diagnostics.ts)
   |     - Haar wavelet MAD noise (luminance + chroma)
   |     - Laplacian blur, Shannon entropy, backlight ratio
   |     - Shades-of-Gray CAT16 illuminant, dark-channel haze, JPEG blocking
   |     - PIQE, FISH, content classifier (photo / anime / manga)
   |
   +-- Execution Pipeline (src/dsp/pipeline.ts)
         1. Pre-conditioning: structure tensor deblur + subpixel depixelize (restore.ts)
         2. Dehazing: DCP or CAP (dehaze.ts)
         3. Scaling / SR:
            - PureDSP: EASU Lanczos-4 (upsample.ts)
            - Neural / Hybrid: tiled ONNX Runtime via Web Worker (src/neural/)
         4. Denoising: integral-image SWF, SWGF, or BayesShrink Haar DWT (filters.ts, restore.ts)
         5. Multiscale & tone: 4-octave Band-Gain / Fast LLF (pyramid.ts), BIMEF (contrast.ts), AgX + Zero-DCE (tone.ts)
         6. Edge clarity: CAS / RCAS (restore.ts)
         7. Color: Oklab / Okhsl / JzAzBz vibrance + CAT16 white balance (color.ts)
         8. Portrait retouch: semantic skin Guided Filter + YuNet eye clarity (portrait.ts, src/neural/portrait.ts)
```

## Core Modules

### 1. DSP Engine (`src/dsp/`)

- **Integral-image side-window filtering (`filters.ts`)**: `sideWindowStats` uses a 2D Summed Area Table over float arrays for O(1) half-window means and variances at any kernel radius.
- **Multiscale pyramids (`pyramid.ts`)**: Implements a 4-octave Band-Gain Laplacian pyramid and an 8-level Fast Local Laplacian Filter (Aubry et al., 2014).
- **Semantic guidance (`semantic.ts`)**: Builds Fast Guided Filter-refined spatial masks for `Sky`, `Foliage`, `Skin`, `Shadow`, and `Structure`.
- **Color and tone (`color.ts`, `tone.ts`, `contrast.ts`)**: Runs in Oklab, Okhsl, and JzAzBz with CAT16 adaptation, BIMEF multi-exposure fusion, and AgX filmic tone mapping.

### 2. ONNX Web Worker & Model Cache (`src/neural/`)

- **Dedicated worker (`ortWorker.ts`, `engine.ts`)**: Session creation and inference execute in an ES module Web Worker (`worker: { format: 'es' }` in `vite.config.ts`) so heavy graph compilation does not block the UI thread. ONNX Runtime creates and manages its own WebGPU device (`device.lost` observed via `WeakSet`).
- **Staged init & timeouts**: WebGPU `opt='all'` (18 s) -> WebGPU `opt='disabled'` (12 s) -> WASM (30 s). Inference tiles use per-tile timeouts (`45 s` WebGPU, `120 s` WASM, `30 s` YuNet).
- **Immediate cancel**: `abortActiveNeuralWork()` clears in-flight calls and terminates the worker immediately when Cancel is clicked or the app unmounts.
- **Buffer-planner sanitizer (`ortWorker.ts`)**: `sanitizeCollidingOutputDimParams` patches colliding spatial `dim_param` names on `graph.output` in place (equal-length ASCII, no byte shift) and `enableMemPattern: false` prevents WebGPU NHWC buffer-reuse shape mismatches.
- **Memory lifecycle**: Tensors are disposed in `finally`, output and tile `ArrayBuffer` payloads are transferred rather than cloned where possible, model init transfers the buffer on its final attempt without cloning, and LRU session eviction runs across both WebGPU and WASM SR sessions in the worker and `sessionCache`.
- **Overlap-tile blending (`engine.ts`)**: SR models run in overlapping cosine-feathered tiles (`256px` reflect-padded for `RealPLKSR`, even-padded for `MangaJaNai 2x`). Native `2x` models keep full `1:1` input resolution when `2x` fast path is enabled.
- **IndexedDB registry (`models.ts`, `zeroDceEmbedded.ts`)**: Stores downloaded or imported `.onnx` weights in `purescale-onnx-models`. `Zero-DCE` (106 KB) is also available as a lazy-loaded module so it works even if binary `.onnx` serving is unavailable.
- **Control gating (`App.tsx`)**: `reconcileConfigWithModels` keeps uncached styles, upscalers, `Zero-DCE`, and `YuNet` disabled until available locally.

### 3. Canvas Viewport (`src/components/InteractiveCanvas.tsx`)

- Uses Pointer Events with `setPointerCapture` for drag panning and split-divider scrubbing, plus touch 1-finger pan, 2-finger pinch-zoom, and double-tap fit/center.
- Coalesces redraws and split changes via `requestAnimationFrame` with DPR capped at `2` and skips drop-shadow blur during active drags.
- Enforces `max_megapixels` before full-resolution scaling/inference.

### 4. Batch Queue (`src/components/BatchEnhanceCard.tsx`)

- Processes multiple files sequentially with shared settings or per-image Auto-tune.
- Releases decoded bitmaps, intermediate canvases, and object URLs after each item, and exports individual files or a ZIP archive via `jszip`.

### 5. Layout & Theming (`src/App.tsx`, `src/index.css`)

- Desktop (`> 1120px`): top bar, vertical nav rail, `376px` inspector sheet, and canvas stage.
- Compact desktop / tablet landscape (`<= 1120px`): `70px` rail and `332px` inspector sheet.
- Tablet portrait / phone (`<= 860px` / `<= 560px`): stage above an expandable bottom inspector sheet and bottom navigation bar.
- CSS custom-property themes for `[data-theme='dark']` and `[data-theme='light']`, synced with `<meta name="theme-color">`, honoring `prefers-reduced-motion`.
