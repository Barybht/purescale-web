# Presets & Style Profiles Reference

`purescale-web` includes **20 scene presets** in the **Profiles** tab, plus **3 automatic content style profiles** (`photo`, `anime`, `manga`).

Applying a preset loads its DSP parameters while preserving your current **Processing engine**, **Export format**, **Memory guard**, upscaler selection, **Auto-detect content style**, and **Zero-DCE** settings (`getPresetConfig` in `src/types/purescale.ts`).

---

## Summary Index

| Preset | Best For | Key Pipeline Highlights |
| :--- | :--- | :--- |
| **Balanced** | Everyday photos | `RCAS 1.05`, `SWGF 30`, `BIMEF 1.65`, `Band-Gain`, `Oklab 1.08` |
| **Portrait** | People & headshots | `SWGF 38`, `Portrait Smooth 48`, `YuNet Eyes 1.45`, `Okhsl 1.07`, `AgX 0.95` |
| **Landscape** | Nature, skies & vistas | `CAP Dehaze 0.50`, `Fast LLF`, `Local Tone`, `JzAzBz 1.15`, `RCAS 1.25` |
| **Low-Light** | Night & dim interiors | `BayesShrink 62`, `Brightness +6`, `Shadow Boost 0.72`, `AgX 1.05`, `JzAzBz` |
| **Art** | Digital illustrations | `RCAS 1.20`, `SWGF 22`, `Band-Gain`, `Okhsl 1.12`, `SR Style: Anime` |
| **Manga** | Screentones & B&W ink | `CAS 0.75`, `Denoise Off`, `Contrast Off`, `Semantic Off`, `SR Style: Manga` |
| **Fast** | Rapid previews & batch speed | `CAS 0.85`, `Diagnostics Off`, `Denoise Off`, `Pyramid Off`, `Fast 2× On` |
| **Document** | Scanned text & pages | `CAS 1.45`, `Contrast 2.25`, `Brightness +5`, `Structure 1.30`, `Denoise Off` |
| **Vintage** | Soft nostalgic film tones | `SWGF 40`, `AgX 0.90`, `Temp +8 / Tint +2`, `Okhsl 1.12`, `Fast LLF` |
| **Compression-Fix** | Heavy JPEG & web rips | `Depixel 75`, `Deblur 15`, `BayesShrink 48`, `RCAS 0.80` |
| **Cinema** | Film-like wide dynamic range | `AgX 1.18`, `Highlight Rec 0.78`, `Fast LLF`, `JzAzBz 1.12` |
| **Macro** | Close-up textures & insects | `Deblur 15`, `RCAS 1.35`, `Micro-Texture 1.42`, `Fast LLF`, `JzAzBz` |
| **Pixel-Art** | Retro sprites & crisp pixels | `CAS 0.45`, `Denoise Off`, `Contrast Off`, `Pyramid Off`, `Semantic Off` |
| **Golden-Hour** | Sunsets & warm backlit scenes | `AgX 1.08`, `Temp +16 / Tint +5`, `Highlight Rec 0.72`, `JzAzBz 1.16` |
| **Astro** | Night skies & astrophotography | `BayesShrink 50`, `Contrast 2.35`, `Temp -6`, `Structure 1.25`, `RCAS 0.65` |
| **Underwater** | Diving & turbid water shots | `CAP Dehaze 0.70`, `Temp +26 / Tint -18`, `Okhsl 1.18`, `Fast LLF` |
| **Wildlife** | Animals, fur & feathers | `Micro-Texture 1.45`, `RCAS 1.30`, `Eye Clarity 1.25`, `Fast LLF` |
| **Architecture** | Buildings & city exteriors | `CAP Dehaze 0.35`, `Highlight Rec 0.78`, `AgX 1.08`, `Structure 1.22` |
| **Street** | Candid & urban photography | `Structure 1.32`, `Contrast 2.10`, `AgX 1.15`, `SWGF 15`, `RCAS 1.25` |
| **Film-Noir** | High-contrast monochrome feel | `AgX 1.28`, `Contrast 2.45`, `BayesShrink 20`, `Vibrance 1.0`, `Structure 1.30` |

---

## Detailed Parameter Breakdown (All 20 Presets)

All presets start at `scale: 2.0×` and inherit unmodified baseline defaults (`enable_diagnostics: true`, `color_tint: 0`, `depixel_strength: 0`, `deblur_strength: 0`) unless explicitly overridden below.

### 1. Balanced
- **Purpose**: All-around everyday photography, screenshots, and mixed scenes.
- **Sharpen**: `RCAS` · strength `1.05`
- **Denoise**: `SWGF` · intensity `30`
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.18` · structure `1.10` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.65` · brightness `0` · display `Standard` · local tone `Off`
- **Color**: `Oklab` · vibrance `1.08` · temp `0`
- **Portrait**: Skin smoothing `30` · eye clarity `1.30`

### 2. Portrait
- **Purpose**: Natural skin smoothing, facial eye catchlight clarity, and flattering highlight rolloff.
- **Sharpen**: `RCAS` · strength `0.85`
- **Denoise**: `SWGF` · intensity `38`
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.05` · structure `1.05` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.45` · brightness `+2` · `Local Tone` (`0.35`, highlight recovery `0.55`, shadow boost `0.45`) · display `AgX` (`0.95`)
- **Color**: `Okhsl` (hue-locked skin tones) · vibrance `1.07` · temp `+4`
- **Portrait**: Skin smoothing `48` · eye clarity `1.45`

### 3. Landscape
- **Purpose**: Distant haze clearing, lush foliage micro-texture, and rich blue skies without dark halos.
- **Sharpen**: `RCAS` · strength `1.25`
- **Denoise**: `SWGF` · intensity `25`
- **Dehaze**: `CAP` · strength `0.50`
- **Pyramid**: `Fast LLF` · micro-texture `1.30` · structure `1.20` · dynamic range `0.20` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `2.00` · `Local Tone` (`0.45`, highlight recovery `0.65`, shadow boost `0.40`)
- **Color**: `JzAzBz` · vibrance `1.15`
- **Portrait**: Off (`0` / `1.0`)

### 4. Low-Light
- **Purpose**: High-ISO indoor, evening, and dim shots requiring strong noise cleanup and lifted shadows.
- **Sharpen**: `RCAS` · strength `0.85`
- **Denoise**: `BayesShrink` · intensity `62`
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.08` · structure `1.10` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.95` · brightness `+6` · `Local Tone` (`0.55`, highlight recovery `0.45`, shadow boost `0.72`) · display `AgX` (`1.05`)
- **Color**: `JzAzBz` · vibrance `1.06` · temp `-4`
- **Portrait**: Off (`0` / `1.0`)

### 5. Art
- **Purpose**: Digital paintings, illustrations, concept art, and cel-shaded color artwork.
- **Sharpen**: `RCAS` · strength `1.20`
- **Denoise**: `SWGF` · intensity `22`
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.20` · structure `1.20` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.35` · local tone `Off`
- **Color**: `Okhsl` · vibrance `1.12`
- **Portrait**: Off (`0` / `1.0`) · **Neural Style**: `anime`

### 6. Manga
- **Purpose**: Black-and-white comics, crisp ink contours, and fine screentone dot preservation.
- **Sharpen**: `CAS` · strength `0.75`
- **Denoise**: Disabled (`Off`) to protect screentones
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.00` · structure `1.10` · dynamic range `0.00` · semantic guidance `Off`
- **Tone & Contrast**: `BIMEF` Disabled · local tone `Off`
- **Color**: Vibrance `1.00` · temp `0`
- **Portrait**: Off (`0` / `1.0`) · **Neural Style**: `manga` (`MangaJaNai`)

### 7. Fast
- **Purpose**: Maximum processing throughput by bypassing diagnostics, denoising, pyramids, and semantic masks.
- **Sharpen**: `CAS` · strength `0.85`
- **Denoise**: Disabled
- **Dehaze**: Disabled
- **Pyramid**: Disabled · semantic guidance `Off` · signal diagnostics `Off`
- **Tone & Contrast**: `BIMEF` `1.45` · local tone `Off`
- **Color**: Vibrance `1.05`
- **Neural Fast Path**: `enable_fast_2x: true`

### 8. Document
- **Purpose**: Scanned pages, receipts, whiteboards, and high-legibility text clarity.
- **Sharpen**: `CAS` · strength `1.45`
- **Denoise**: Disabled
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.05` · structure `1.30` · semantic guidance `Off`
- **Tone & Contrast**: `BIMEF` `2.25` · brightness `+5` · local tone `Off`
- **Color**: Vibrance `1.00`
- **Portrait**: Off (`0` / `1.0`)

### 9. Vintage
- **Purpose**: Soft, warm analog film look with gentle shadow lift and rolled highlights.
- **Sharpen**: `RCAS` · strength `0.80`
- **Denoise**: `SWGF` · intensity `40`
- **Dehaze**: Disabled
- **Pyramid**: `Fast LLF` · micro-texture `1.12` · structure `1.08` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.55` · brightness `+2` · `Local Tone` (`0.50`, highlight recovery `0.55`, shadow boost `0.55`) · display `AgX` (`0.90`)
- **Color**: `Okhsl` · vibrance `1.12` · temp `+8` · tint `+2`
- **Portrait**: Skin smoothing `25` · eye clarity `1.20`

### 10. Compression-Fix
- **Purpose**: Restoring heavily compressed JPEGs, thumbnails, and blocky web downloads.
- **Pre-Restoration**: Subpixel anti-aliasing (`depixel_strength`) `75` · shock deblur `15`
- **Sharpen**: `RCAS` · strength `0.80`
- **Denoise**: `BayesShrink` · intensity `48`
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.05` · structure `1.08` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.45` · local tone `Off`
- **Color**: `Oklab` · vibrance `1.05`
- **Portrait**: Off (`0` / `1.0`)

### 11. Cinema
- **Purpose**: Filmic highlight protection, rich shadow separation, and theatrical color rendition.
- **Sharpen**: `RCAS` · strength `1.05`
- **Denoise**: `SWGF` · intensity `32`
- **Dehaze**: Disabled
- **Pyramid**: `Fast LLF` · micro-texture `1.20` · structure `1.15` · dynamic range `0.20` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.70` · `Local Tone` (`0.55`, highlight recovery `0.78`, shadow boost `0.35`) · display `AgX` (`1.18`)
- **Color**: `JzAzBz` · vibrance `1.12`
- **Portrait**: Skin smoothing `15` · eye clarity `1.20`

### 12. Macro
- **Purpose**: Close-up flowers, insects, products, fabric weaves, and intricate surface detail.
- **Pre-Restoration**: Shock deblur `15`
- **Sharpen**: `RCAS` · strength `1.35`
- **Denoise**: `SWGF` · intensity `22`
- **Dehaze**: Disabled
- **Pyramid**: `Fast LLF` · micro-texture `1.42` · structure `1.15` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.75` · local tone `Off`
- **Color**: `JzAzBz` · vibrance `1.08`
- **Portrait**: Off (`0` / `1.0`)

### 13. Pixel-Art
- **Purpose**: Retro pixel sprites, game UI tiles, and clean hard-edge pixel art without haloing or blur.
- **Sharpen**: `CAS` · strength `0.45`
- **Denoise**: Disabled
- **Dehaze**: Disabled
- **Pyramid**: Disabled (`micro_texture: 1.00`, `structure_boost: 1.00`) · semantic guidance `Off`
- **Tone & Contrast**: `BIMEF` Disabled · local tone `Off`
- **Color**: Vibrance `1.00`
- **Portrait**: Off (`0` / `1.0`) · **Neural Style**: `anime`

### 14. Golden-Hour
- **Purpose**: Warm sunset portraits and golden landscapes with preserved bright sun/sky peaks.
- **Sharpen**: `RCAS` · strength `1.10`
- **Denoise**: `SWGF` · intensity `28`
- **Dehaze**: Disabled
- **Pyramid**: `Fast LLF` · micro-texture `1.22` · structure `1.15` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.65` · brightness `+1` · `Local Tone` (`0.55`, highlight recovery `0.72`, shadow boost `0.45`) · display `AgX` (`1.08`)
- **Color**: `JzAzBz` · vibrance `1.16` · temp `+16` · tint `+5`
- **Portrait**: Skin smoothing `20` · eye clarity `1.25`

### 15. Astro
- **Purpose**: Starfields, Milky Way captures, and night-sky photos without ringing around bright stars.
- **Sharpen**: `RCAS` · strength `0.65`
- **Denoise**: `BayesShrink` · intensity `50`
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.15` · structure `1.25` · semantic guidance `Off`
- **Tone & Contrast**: `BIMEF` `2.35` · `Local Tone` (`0.42`, highlight recovery `0.25`, shadow boost `0.20`)
- **Color**: `JzAzBz` · vibrance `1.12` · temp `-6`
- **Portrait**: Off (`0` / `1.0`)

### 16. Underwater
- **Purpose**: Cuts blue/green water turbidity while restoring natural reds and warm contrast.
- **Sharpen**: `RCAS` · strength `1.20`
- **Denoise**: `SWGF` · intensity `34`
- **Dehaze**: `CAP` · strength `0.70`
- **Pyramid**: `Fast LLF` · micro-texture `1.28` · structure `1.18` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.90` · brightness `+2` · `Local Tone` (`0.55`, highlight recovery `0.40`, shadow boost `0.60`)
- **Color**: `Okhsl` · vibrance `1.18` · temp `+26` · tint `-18`
- **Portrait**: Off (`0` / `1.0`)

### 17. Wildlife
- **Purpose**: Animals, birds, plumage, and fur with strong fine micro-texture and sharp animal eyes.
- **Sharpen**: `RCAS` · strength `1.30`
- **Denoise**: `SWGF` · intensity `26`
- **Dehaze**: Disabled
- **Pyramid**: `Fast LLF` · micro-texture `1.45` · structure `1.15` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.65` · local tone `Off`
- **Color**: `Oklab` · vibrance `1.08`
- **Portrait**: Skin smoothing `0` · eye clarity `1.25`

### 18. Architecture
- **Purpose**: Cityscapes, interiors, glass facades, and crisp geometric lines with window highlight rescue.
- **Sharpen**: `RCAS` · strength `1.20`
- **Denoise**: `SWGF` · intensity `26`
- **Dehaze**: `CAP` · strength `0.35`
- **Pyramid**: `Fast LLF` · micro-texture `1.25` · structure `1.22` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `1.80` · `Local Tone` (`0.55`, highlight recovery `0.78`, shadow boost `0.48`) · display `AgX` (`1.08`)
- **Color**: `Oklab` · vibrance `1.08`
- **Portrait**: Off (`0` / `1.0`)

### 19. Street
- **Purpose**: High-character candid and urban photography with punchy structure and crisp filmic contrast.
- **Sharpen**: `RCAS` · strength `1.25`
- **Denoise**: `SWGF` · intensity `15`
- **Dehaze**: Disabled
- **Pyramid**: `Fast LLF` · micro-texture `1.28` · structure `1.32` · semantic guidance `On`
- **Tone & Contrast**: `BIMEF` `2.10` · `Local Tone` (`0.42`, highlight recovery `0.55`, shadow boost `0.25`) · display `AgX` (`1.15`)
- **Color**: `Oklab` · vibrance `1.02`
- **Portrait**: Skin smoothing `0` · eye clarity `1.10`

### 20. Film-Noir
- **Purpose**: Dramatic high-contrast moody atmosphere with crisp micro-structure and clean grain suppression.
- **Sharpen**: `RCAS` · strength `1.20`
- **Denoise**: `BayesShrink` · intensity `20`
- **Dehaze**: Disabled
- **Pyramid**: `Band-Gain` · micro-texture `1.20` · structure `1.30` · semantic guidance `Off`
- **Tone & Contrast**: `BIMEF` `2.45` · `Local Tone` (`0.48`, highlight recovery `0.65`, shadow boost `0.20`) · display `AgX` (`1.28`)
- **Color**: Vibrance `1.00`
- **Portrait**: Off (`0` / `1.0`)

---

## Automatic Content Style Profiles

When **Auto-detect content style** is enabled in Neural / Hybrid modes (or via `Auto` / `style_profile`), PureScale classifies the image (`photo` / `anime` / `manga`) and applies non-intrusive profile defaults to any field still at its factory default:

| Style Profile | Applied Overrides (on untouched defaults) |
| :--- | :--- |
| **`photo`** | Uses user/preset photographic settings unchanged |
| **`anime`** | `SWGF/denoise 25`, `micro_texture 1.05`, `structure_boost 1.15`, `sharpen_strength 0.80`, `contrast_boost 1.50`, `vibrance_boost 1.08`, portrait retouch `Off` |
| **`manga`** | `denoise Off`, `contrast Off`, `vibrance 1.00`, `micro_texture 1.00`, `structure_boost 1.05`, `sharpen_strength 0.70`, semantic & local tone `Off`, portrait retouch `Off` |
