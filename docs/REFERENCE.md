# Engines, Models, Diagnostics & Controls Reference

Reference for processing engines, ONNX models, diagnostic metrics, and controls in `purescale-web`.

---

## 1. Processing Engines (`Profiles` Tab)

| Engine | Enum | Execution Path | When to Use |
| :--- | :--- | :--- | :--- |
| **PureDSP** | `puredsp` | Pre-restoration -> Dehaze -> EASU Lanczos-4 -> Denoise -> Multiscale Pyramid -> BIMEF/Local Tone/AgX/Zero-DCE -> CAS/RCAS -> Perceptual Color/CAT16 -> Portrait Retouch | Deterministic enhancement with no model downloads |
| **Neural AI** | `neural` | Tiled ONNX super-resolution (`Photo` 2x/4x, `Anime` 2x/4x, or `MangaJaNai` 2x/4x) + optional multiscale pyramid + semantic portrait smoothing | Texture recovery, anime linework, manga screentones, compression cleanup |
| **Hybrid** | `hybrid` | Tiled ONNX super-resolution combined with the full PureDSP denoise, dehaze, pyramid, tone, color, sharpening, and portrait pipeline | Learned upscaling combined with analytical tone and color control |

> **Gating policy**: `Neural AI` and `Hybrid` remain disabled until at least one super-resolution `.onnx` model is cached or imported in **Neural models**. Individual style and model buttons follow the same rule.

---

## 2. Optional ONNX Neural Models

All models execute in a dedicated Web Worker (`src/neural/ortWorker.ts`) via **ONNX Runtime Web** (WebGPU with staged fallback to WASM, abort-on-cancel worker termination, and LRU session eviction across both providers) and persist in browser **IndexedDB** (`purescale-onnx-models` database, `models` store). Fallback copies are stored in `public/models/`; `Zero-DCE` also ships as a lazy-loaded module (`src/neural/zeroDceEmbedded.ts`). Click **Download** or **Import `.onnx`** in **Neural models** to manage local weights.

| Key | Display Label | Model ID | Task | Native Scale | Approx. Size | Tile Mode | License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `photo` | `Real-ESRGAN 4×` | `realesr-general-x4v3` | Everyday photographic SR & mild JPEG cleanup | `4×` | `4.87 MB` | `128–192px` overlap | BSD-3-Clause |
| `span` | `SPAN 4×` | `4xPurePhoto-Span` | Swift ultra-compact photo enhancer | `4×` | `1.72 MB` | `128–192px` overlap | MIT |
| `nomos4x` | `Nomos2 MoSR 4×` | `4xNomos2_hq_mosr` | Modern high-detail MoSR photographic upscaler | `4×` | `17.29 MB` | `96–160px` overlap | CC0-1.0 |
| `ultrasharp` | `UltraSharp V2 4×` | `4x-UltraSharpV2-Lite` | Crisp texture, architecture & JPEG artifact cleanup | `4×` | `29.91 MB` | `96–160px` overlap | CC-BY-NC-SA-4.0 |
| `realplksr` | `RealPLKSR 4×` | `realplksr-x4` | Large-kernel high-fidelity photo restoration | `4×` | `29.71 MB` | Fixed `256×256` reflect-padded | Apache-2.0 |
| `span2x` | `SPAN 2×` | `2x-spanx2-ch48` | Ultra-fast native 2× photo enlargement | `2×` | `1.66 MB` | `128–192px` overlap | MIT |
| `nomos2x` | `NomosUni 2×` | `2xNomosUni_compact_otf` | Compact native 2× photo & JPEG cleanup | `2×` | `2.41 MB` | `128–192px` overlap | CC0-1.0 |
| `anime` | `Anime 4×` | `realesr-animevideov3-x4` | Cel-shaded illustration & crisp ink linework SR | `4×` | `2.50 MB` | `128–192px` overlap | BSD-3-Clause |
| `animesharp2x` | `AnimeSharp V2 2×` | `2x-AnimeSharpV2-MoSR` | High-clarity native 2× anime & digital art SR | `2×` | `17.40 MB` | `96–160px` overlap | CC-BY-NC-SA-4.0 |
| `manga` | `MangaJaNai 2×` | `2x_MangaJaNai_1400p_V1` | Dedicated 2× manga ink & halftone screentone SR | `2×` | `67.19 MB` | `96–128px` (even-padded) | CC-BY-NC-4.0 |
| `manga4x` | `MangaJaNai 4×` | `4x_MangaJaNai_1400p_V1` | Full 4× upscaling for low-res manga scans | `4×` | `67.17 MB` | `96–128px` overlap | CC-BY-NC-4.0 |
| `zerodce` | `Zero-DCE` | `zero_dce` | Zero-reference low-light illumination curves | `1×` | `106 KB` | Full/scaled frame (×12) | MIT |
| `yunet` | `YuNet Face` | `face_detection_yunet_2023mar` | 5-point face & eye landmark detector | `1×` | `233 KB` | Fixed `640×640` letterbox | Apache-2.0 |

---

## 3. Signal Diagnostics HUD & Auto-Enhance

When **Signal diagnostics** is enabled (or upon loading an image), PureScale analyzes the raw input across 11 computer vision metrics:

| Metric | Method | Output & Meaning |
| :--- | :--- | :--- |
| **Noise ($\hat{\sigma}$)** | Haar Wavelet MAD | Luminance grain estimate (`Clean`, `Mild`, `Moderate`, `Heavy`) |
| **Chroma Noise** | Opponent Wavelet MAD | Chrominance color speckle (`Clean` to `Heavy`) |
| **Optical Blur** | Laplacian Spectral Focus | Measures edge softness (`Sharp`, `Balanced`, `Soft`, `Blurred`) |
| **Dynamic Range & Entropy** | Shannon Histogram + Clipping % | Spread, mean luminance, crushed shadows %, and clipped highlights % |
| **Backlight Ratio** | Center vs. Surround Luminance | Flags backlit subjects needing shadow toe lift |
| **Illuminant Cast** | $L_p$ Shades-of-Gray CAT16 | Estimates color cast in temperature & green/magenta tint offsets |
| **Haze Index** | Dark Channel Prior Transmission | Quantifies fog, mist, or underwater turbidity |
| **JPEG Blocking** | 8×8 DCT Boundary Discontinuity | Detects block compression seams along 8px grid boundaries |
| **PIQE** | No-Reference Block Distortion | Evaluates local blockiness, noise, and spatial distortion |
| **FISH** | Multi-Scale Haar Energy | Weighted high-frequency sharpness index (`Sharp`, `Balanced`, `Soft`, `Blurred`) |
| **Style & Semantics** | Dual-Scale Palette, Ink Ridges, Screentones & Masks | Classifies `photo` / `anime` / `manga` via a `256px` 5-bit palette pass plus native `1:1` dark/white ink line ridges, flat plateaus, and halftone screentone oscillation, alongside `%` coverage of `Sky`, `Foliage`, `Skin`, `Shadow`, `Structure` |

Clicking **Auto** (`Ctrl+A`) runs style-aware and semantic-aware `autoTuneParameters` over the diagnostics to synthesize optimal tuning for `Photo`, `Anime`, or `Manga` (protecting manga ink/screentones, softening anime shifts, using `Okhsl`/skin smoothing only when skin is present, gating Zero-DCE on severe low-light when cached, and switching to a matching cached neural model), then immediately runs enhancement.

---

## 4. Complete Controls Reference (By Tab)

### Profiles Tab

- **Processing engine**: `PureDSP` | `Neural AI` | `Hybrid` (default: `PureDSP`)
- **Magnification scale**: `1.0×` – `4.0×` in `0.5×` steps (default: `2.0×`)
- **Neural style** *(Neural / Hybrid)*: `Photo` | `Anime` | `Manga` (default: `Photo`)
- **Photo upscaler** *(Neural / Hybrid, Photo style)*: `ESRGAN 4×` | `SPAN 4×` | `Nomos2 4×` | `UltraSharp 4×` | `PLKSR 4×` | `SPAN 2×` | `NomosUni 2×` (default: `ESRGAN 4×`)
- **Anime upscaler** *(Neural / Hybrid, Anime style)*: `AnimeV3 4×` | `AnimeSharp 2×` (default: `AnimeV3 4×`)
- **Manga upscaler** *(Neural / Hybrid, Manga style)*: `MangaJaNai 2×` | `MangaJaNai 4×` (default: `MangaJaNai 2×`)
- **Auto-detect content style**: Dual-scale `Photo`, `Anime`, or `Manga` classifier (5-bit palette compactness + native `1:1` ink ridges, flat plateaus & halftone screentone oscillation) that applies the matching PureDSP profile or cached neural upscaler when confidence $\ge 0.60$ (default: `Off`)
- **Optimized profiles**: Searchable 20-preset picker + `Reset` (`Ctrl+R` / `R`)
- **Signal diagnostics**: Enables real-time signal analysis (default: `On`)
- **Semantic region guidance**: Modulates denoise/sharpen across `Sky`, `Foliage`, `Skin`, `Shadow`, and `Structure` (default: `On`)
- **BIMEF dynamic range fusion**: Synthesizes multi-exposure frames to lift dim midtones evenly (default: `On`)
- **2× neural fast path** *(Neural / Hybrid)*: Pre-downscales input `0.5×` before running `4×` neural SR when target scale $\le 2.0\times$ (~4× faster; native `2×` models automatically stay at full `1:1` input resolution) (default: `Off`)
- **Memory guard**: `10` – `160 MP` in `10 MP` steps (default: `40 MP`) — downscales oversized targets to protect browser memory
- **Export format**: `PNG` (lossless + alpha) | `JPEG` (`95%` quality) | `WebP` (`95%` quality + alpha) (default: `PNG`)

### Detail Tab

- **Sharpening algorithm**: `CAS` | `RCAS` (default: `RCAS`) — `CAS` boosts crisp text/lines; `RCAS` adds peak limiting & noise-floor gating
- **Sharpening strength**: `0.0` – `3.0` in `0.1` steps (default: `1.1`)
- **Enable multiscale pyramid**: Toggles spatial scale separation (default: `On`)
- **Pyramid algorithm**: `Band-Gain` (fast 4-octave) | `Fast LLF` (8-level Aubry Local Laplacian) (default: `Band-Gain`)
- **Micro-texture detail (L1)**: `0.50` – `2.00` in `0.05` steps (default: `1.20`)
- **Structural contours (L2)**: `0.80` – `1.80` in `0.05` steps (default: `1.10`)
- **Dynamic range compression (G3)**: `0.00` – `1.00` in `0.05` steps (default: `0.00`)
- **Subpixel anti-aliasing**: `0` – `100` in `5` steps (default: `0`) — pre-upscale directional depixelization & JPEG block smoothing
- **Shock deblur strength**: `0` – `100` in `5` steps (default: `0`) — structure-tensor morphological edge sharpening

### Clean Tab

- **Enable denoiser**: Toggles pre-upscale noise suppression; auto-skips very clean images (default: `On`)
- **Denoise algorithm**: `SWF` (fast 8-direction half-window) | `SWGF` (side-window local-linear guided filter) | `Bayes` (2-level Haar BayesShrink DWT) (default: `SWF`)
- **Cleaning power**: `10` – `100` in `5` steps (default: `40`)
- **Enable dehazing**: Toggles atmospheric transmission recovery (default: `Off`)
- **Dehaze algorithm**: `DCP` (Dark Channel Prior) | `CAP` (Color Attenuation Prior — fewer sky halos) (default: `DCP`)
- **Dehazing strength**: `0.00` – `1.00` in `0.05` steps (default: `0.50`)

### Color Tab

- **HDR dynamic range boost**: `1.0` – `4.0` in `0.1` steps (default: `1.8`) — controls BIMEF exposure ratio
- **Exposure offset**: `-50` – `+50` in `5` steps (default: `0`)
- **Local tone & highlight recovery**: Toggles edge-aware local luminance remapping (default: `Off`)
  - **Local tone strength**: `0.00` – `1.00` in `0.05` steps (default: `0.50`)
  - **Highlight recovery**: `0.00` – `1.00` in `0.05` steps (default: `0.50`)
  - **Shadow toe boost**: `0.00` – `1.00` in `0.05` steps (default: `0.50`)
- **Display transform**: `Standard` | `AgX` (default: `Standard`)
  - **AgX look punch** *(when AgX active)*: `0.60` – `1.50` in `0.05` steps (default: `1.00`)
- **Zero-DCE low-light AI**: Toggles browser Zero-DCE curve network; disabled until `zerodce` is cached (default: `Off`)
  - **Zero-DCE blend** *(when enabled)*: `0.10` – `1.00` in `0.05` steps (default: `0.75`)
- **Color space**: `Oklab` | `Okhsl` | `JzAzBz` (default: `Oklab`)
- **Perceptual vibrance**: `1.00` – `1.50` in `0.05` steps (default: `1.10`)
- **Color temperature**: `-30` – `+30` in `5` steps (default: `0`) — CAT16 blue/amber axis
- **Green / magenta tint**: `-30` – `+30` in `5` steps (default: `0`) — CAT16 green/magenta axis

### Portrait Tab

- **Guided skin smoothing**: `0` – `100` in `5` steps (default: `35`) — YCrCb skin-masked Fast Guided Filter
- **Eye catchlight sharpness**: `1.0` – `2.0` in `0.1` steps (default: `1.3`) — requires `YuNet Face` cached and `Guided skin smoothing > 0`

### Batch Tab

- **Add images / dropzone**: Queue multiple files for sequential processing (one decoded image held in memory at a time)
- **Processing engine**: `PureDSP` | `Neural AI` | `Hybrid` (missing upscaler weights download when the batch starts)
- **Magnification scale**: `1.0×` – `4.0×` in `0.5×` steps
- **Memory guard**: Optional toggle and pixel cap (`10` – `160 MP`) per queued image
- **Output format**: `PNG` | `JPEG` | `WebP`
- **Auto-tune each image**: Runs diagnostics and per-image auto-tuning instead of applying fixed preset/slider values
- **Export**: Per-item download or combined ZIP download via `jszip`, plus immediate cancel support
