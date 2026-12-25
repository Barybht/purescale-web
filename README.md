# PureScale Web

Client-side computational vision and super-resolution web app. Runs deterministic PureDSP algorithms and WebGPU/WASM ONNX models locally in the browser with no backend server.

![React 19](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?style=flat-square&logo=typescript&logoColor=white)
![Vite 6](https://img.shields.io/badge/Vite-6-646CFF?style=flat-square&logo=vite&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime-WebGPU_%2F_WASM-005CED?style=flat-square)
[![MIT License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[Engines](#processing-engines) · [Pipeline](#pipeline-stages) · [Models](#onnx-models) · [Profiles](#presets) · [Development](#local-development) · [Architecture](docs/ARCHITECTURE.md) · [Reference](docs/REFERENCE.md) · [Presets](docs/PRESETS.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Live app: [purescale-image-enhancer.ai.studio](https://purescale-image-enhancer.ai.studio/)

All image analysis, filtering, batch export, and ONNX inference execute in the browser. No images or weights are uploaded to a server.

---

## Features

- **Local Processing**: Runs client-side on desktop, tablet, and phone browsers. PureDSP works with no model downloads.
- **Dedicated ONNX Web Worker**: Session initialization and tiled inference run off the main thread (`src/neural/ortWorker.ts`) with WebGPU acceleration, staged fallback to WASM, and immediate worker termination on cancel.
- **Signal Diagnostics & Auto-Tune**: Measures wavelet MAD luminance/chroma noise, Laplacian blur, Shannon dynamic-range entropy, backlight ratio, Shades-of-Gray CAT16 illuminant cast, dark-channel haze, JPEG 8x8 blocking, PIQE, FISH, and content style (`photo` / `anime` / `manga`). Auto-tune derives parameters from those measurements.
- **IndexedDB Model Cache & Local Import**: Download optional models on demand or import local `.onnx` files in the **Neural models** panel. Uncached options stay disabled until available locally.
- **Batch Queue & ZIP Export**: Process multiple images with shared settings (or per-image Auto-tune), per-item progress/cancel, and single-file or ZIP download via `jszip`.
- **Responsive Layout**: Three-pane desktop layout with dark/light themes, plus bottom navigation and an expandable inspector sheet on smaller viewports with touch pan, pinch-zoom, double-tap fit, and split-divider dragging.

---

## Processing Engines

| Engine | Stack | Best For | Requirements |
| :--- | :--- | :--- | :--- |
| **PureDSP** | Structure tensor deblur, DCP/CAP dehaze, EASU Lanczos-4, SWF/SWGF/BayesShrink denoise, 4-octave Band-Gain/Fast LLF pyramids, CAS/RCAS, BIMEF, AgX, Oklab/Okhsl/JzAzBz, CAT16 | Fast deterministic enhancement without model downloads | None |
| **Neural AI** | Tiled ONNX super-resolution (7 `Photo` 2x/4x, 2 `Anime` 2x/4x, 2 `MangaJaNai` 2x/4x) + optional multiscale pyramid polish and semantic portrait smoothing | Texture recovery, anime linework, manga screentones, compression cleanup | Cached or imported upscaler `.onnx` |
| **Hybrid** | ONNX super-resolution paired with the full PureDSP denoise, dehaze, pyramid, tone, color, sharpening, and portrait pipeline | Learned upscaling combined with analytical tone and color control | Cached or imported upscaler `.onnx` |

---

## Pipeline Stages

| Stage | Algorithms | Purpose |
| :--- | :--- | :--- |
| **1. Signal Diagnostics** | Haar wavelet MAD, Laplacian blur, entropy/clipping, backlight ratio, $L_p$ Shades-of-Gray, dark-channel haze, JPEG blocking, PIQE, FISH | Measures image degradation for inspection or `Auto` tuning |
| **2. Semantic Guidance** | Opponent chromatic masks refined with Fast Guided Filter | Spatial masks (`Sky`, `Foliage`, `Skin`, `Shadow`, `Structure`) modulate filtering per region |
| **3. Optical Conditioning** | Structure tensor shock deblur, directional subpixel depixelization | Tightens soft focus and reduces JPEG blocking or aliasing before scaling |
| **4. Atmospheric Dehaze** | Dark Channel Prior (`DCP`), Color Attenuation Prior (`CAP`) | Reduces haze and turbidity; `CAP` avoids dark sky halos |
| **5. Scaling / Super-Res** | `EASU` directional sinc interpolation or tiled ONNX SR | Scales `1.0x-4.0x` with cosine-feathered overlap tiling and a megapixel guard |
| **6. Denoising** | Integral-image `SWF`, `SWGF`, 2-level Haar `BayesShrink` | Reduces luminance/chroma noise while preserving edges |
| **7. Multiscale & Tone** | 4-octave Band-Gain pyramid, Fast LLF, `BIMEF`, `AgX`, optional `Zero-DCE` | Adjusts local dynamic range and highlight rolloff |
| **8. Edge Clarity** | `CAS`, `RCAS` | Local contrast-adaptive sharpening with peak limiting |
| **9. Perceptual Color** | `Oklab`, `Okhsl`, `JzAzBz` vibrance, `CAT16` white balance | Adjusts saturation and white balance without hue shifts |
| **10. Portrait Retouch** | Skin-masked Fast Guided Filter, `YuNet` 5-point eye landmark clarity | Smooths skin and sharpens eye catchlights |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/REFERENCE.md](docs/REFERENCE.md) for details.

---

## ONNX Models

Models persist in browser **IndexedDB** (`purescale-onnx-models`). Use **Download** or **Import `.onnx`** in the **Neural models** card (`Profiles` tab). Verified fallback copies live in `public/models/`, and `Zero-DCE` is also bundled as a lazy-loaded module (`src/neural/zeroDceEmbedded.ts`).

| Model Key | Display Name | Task | Native Scale | Approx. Size | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `photo` | `Real-ESRGAN 4×` (`realesr-general-x4v3`) | Everyday photographic super-resolution | 4× | ~4.9 MB | BSD-3-Clause |
| `span` | `SPAN 4×` (`4xPurePhoto-Span`) | Lightweight photo super-resolution | 4× | ~1.7 MB | MIT |
| `nomos4x` | `Nomos2 MoSR 4×` (`4xNomos2_hq_mosr`) | MoSR photo upscaler | 4× | ~17.3 MB | CC0-1.0 |
| `ultrasharp` | `UltraSharp V2 4×` (`4x-UltraSharpV2-Lite`) | Textures, renders, compression cleanup | 4× | ~29.9 MB | CC-BY-NC-SA-4.0 |
| `realplksr` | `RealPLKSR 4×` (`realplksr-x4`) | Large-kernel photo restoration (256px tiles) | 4× | ~29.7 MB | Apache-2.0 |
| `span2x` | `SPAN 2×` (`2x-spanx2-ch48`) | Fast native 2× photo upscaler | 2× | ~1.7 MB | MIT |
| `nomos2x` | `NomosUni 2×` (`2xNomosUni_compact_otf`) | Compact native 2× photo and JPEG cleanup | 2× | ~2.4 MB | CC0-1.0 |
| `anime` | `Anime 4×` (`realesr-animevideov3-x4`) | Cel-shaded illustration and linework | 4× | ~2.5 MB | BSD-3-Clause |
| `animesharp2x` | `AnimeSharp V2 2×` (`2x-AnimeSharpV2-MoSR`) | Native 2× anime and digital art MoSR | 2× | ~17.4 MB | CC-BY-NC-SA-4.0 |
| `manga` | `MangaJaNai 2×` (`2x_MangaJaNai_1400p_V1`) | Manga ink and halftone screentones | 2× | ~67.2 MB | CC-BY-NC-4.0 |
| `manga4x` | `MangaJaNai 4×` (`4x_MangaJaNai_1400p_V1`) | 4× upscaling for low-res manga scans | 4× | ~67.2 MB | CC-BY-NC-4.0 |
| `zerodce` | `Zero-DCE` (`zero_dce`) | Low-light illumination curve network | 1× | ~106 KB | MIT |
| `yunet` | `YuNet Face` (`face_detection_yunet_2023mar`) | Face and eye landmark detection | 1× | ~233 KB | Apache-2.0 |

---

## Presets

20 scene presets are available from the searchable picker in the **Profiles** tab:

| Profile | Summary | Profile | Summary |
| :--- | :--- | :--- | :--- |
| **Balanced** | RCAS clarity, SWGF denoise, mild Oklab vibrance | **Cinema** | AgX contrast curve, Fast LLF depth, JzAzBz color |
| **Portrait** | SWGF skin smoothing, eye clarity, Okhsl tones, AgX rolloff | **Macro** | Micro-texture boost, mild deblur, Fast LLF depth |
| **Landscape** | Fast LLF local contrast, CAP dehaze, JzAzBz vibrance | **Pixel-Art** | Low sharpening with contrast and pyramid disabled |
| **Low-Light** | BayesShrink denoise, AgX highlights, shadow lift | **Golden-Hour** | Warm highlight protection with AgX and JzAzBz |
| **Art** | Clean illustration scaling with Okhsl color | **Astro** | Wavelet denoise and high contrast for starfields |
| **Manga** | Ink line and screentone preservation without tone shift | **Underwater** | CAP turbidity clearing and warm WB correction |
| **Fast** | Diagnostics, denoise, and pyramid disabled; 2× fast path on | **Wildlife** | Fur and feather micro-texture with Fast LLF |
| **Document** | High-contrast sharpening for scanned text and pages | **Architecture** | Geometry contrast, mild CAP dehaze, highlight recovery |
| **Vintage** | Warm AgX curve with shadow lift and soft contrast | **Street** | High structure contrast with AgX curve |
| **Compression-Fix** | Subpixel depixelization and BayesShrink JPEG cleanup | **Film-Noir** | High-contrast AgX monochrome curve |

See [docs/PRESETS.md](docs/PRESETS.md) for parameter values and the 3 automatic content style profiles (`photo`, `anime`, `manga`).

---

## Local Development

### Prerequisites

- Node.js 20+ and npm (or Bun)

### Commands

```bash
git clone https://github.com/Barybht/purescale-web.git
cd purescale-web

npm install
npm run dev      # http://localhost:3000
npm run lint     # tsc --noEmit
npm run build    # production build in dist/
npm run preview  # preview dist/ at http://localhost:3000
```

### Browser Support

| Browser | PureDSP | ONNX Backend | Model Cache |
| :--- | :--- | :--- | :--- |
| Chrome / Edge (Desktop & Android) | Full | WebGPU (with WASM fallback) | IndexedDB |
| Firefox / Safari (macOS & iOS) | Full | WASM (WebGPU where enabled) | IndexedDB |

`vite-plugin-static-copy` copies the ONNX Runtime WASM/MJS runtime files into `dist/ort/` during build, so `dist/` deploys to any static host (GitHub Pages, Cloudflare Pages, Vercel, Netlify).

---

## Controls & Shortcuts

| Action | Desktop | Touch |
| :--- | :--- | :--- |
| **Open image** | `Ctrl+O` or drag and drop | Tap **Open** |
| **Enhance / Auto-tune** | `Ctrl+E` / `Ctrl+A` | Tap **Enhance image** / **Auto** |
| **Compare views** | `Space` (Original / Enhanced / Split) | Tap **Enhanced / Original / Split** |
| **Split divider** | Drag divider or scrub `%` pill (double-click to center) | 1-finger drag or scrub `%` pill (double-tap to center) |
| **Pan & Zoom** | Drag / scroll / `+` `-` / `F` fit / `1` 100% | 1-finger pan / pinch-zoom / double-tap fit |
| **Reset parameters** | `Ctrl+R` or `R` | Tap **Reset** in Profiles |
| **Save result** | `Ctrl+S` (PNG, JPEG, or WebP) | Tap **Save** |

---

## Repository Layout

```text
├── .github/workflows/ci.yml   # Node 20/22 typecheck and build workflow
├── docs/
│   ├── ARCHITECTURE.md        # DSP pipeline, worker/tiling, caching, UI layout
│   ├── PRESETS.md             # Parameter values for all 20 presets and style profiles
│   └── REFERENCE.md           # Engines, models, diagnostics, and controls by tab
├── public/
│   ├── icon.svg               # SVG app icon and favicon
│   └── models/                # Bundled fallback ONNX weights and README
├── src/
│   ├── components/            # UI controls, canvas viewport, model manager, batch queue
│   ├── dsp/                   # Diagnostics, filters, pyramids, color, tone, pipeline
│   ├── neural/                # ONNX Web Worker, runner, IndexedDB registry, YuNet, Zero-DCE
│   ├── types/                 # Config types, style profiles, and 20 presets
│   ├── App.tsx                # Application shell and state management
│   ├── index.css              # Dark/light theme tokens and responsive styles
│   └── main.tsx               # Entry point
├── CHANGELOG.md
├── CONTRIBUTING.md
├── index.html
├── LICENSE
├── metadata.json
├── package.json
├── README.md
├── tsconfig.json
└── vite.config.ts
```

---

## License

MIT — see [LICENSE](LICENSE).
