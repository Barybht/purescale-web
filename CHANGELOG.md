# Changelog

Notable changes to `purescale-web`.

## [1.0.0] — Initial Release

### Added
- Client-side PureDSP pipeline (`SWF`, `SWGF`, `BayesShrink`, 4-octave Band-Gain and Fast LLF pyramids, `CAS`/`RCAS`, `DCP`/`CAP` dehaze, `BIMEF`, `AgX`, `Oklab`/`Okhsl`/`JzAzBz`, `CAT16`, semantic masks).
- Signal diagnostics and Auto-tune (wavelet noise, Laplacian blur, entropy, backlight ratio, illuminant cast, haze, JPEG blocking, PIQE, FISH, `photo`/`anime`/`manga` classifier).
- Dedicated ONNX Web Worker (`src/neural/ortWorker.ts`) with WebGPU acceleration, staged fallback to WASM, immediate abort on cancel, in-place output `dim_param` sanitization with `enableMemPattern: false`, zero-copy buffer transfers, and LRU session eviction across both providers.
- Tiled cosine-feathered inference for 13 browser-cached ONNX models (`Real-ESRGAN 4x`, `SPAN 4x`, `Nomos2 MoSR 4x`, `UltraSharp V2 4x`, `RealPLKSR 4x`, `SPAN 2x`, `NomosUni 2x`, `Anime 4x`, `AnimeSharp V2 2x`, `MangaJaNai 2x`, `MangaJaNai 4x`, `Zero-DCE`, `YuNet Face`) with IndexedDB caching and local `.onnx` import.
- Self-contained lazy-loaded `Zero-DCE` module (`src/neural/zeroDceEmbedded.ts`) for hosts that do not serve binary `.onnx` files.
- Batch enhancement queue (`src/components/BatchEnhanceCard.tsx`) with per-item progress, cancel support, and ZIP download via `jszip`.
- Responsive desktop/tablet/phone workspace with dark/light themes, 20 scene presets, inline help modals, keyboard shortcuts, and touch gestures.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `tsc --noEmit` and `vite build` on Node 20 and 22.
