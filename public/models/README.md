# Bundled Fallback ONNX Models

Local copies of the 13 ONNX models used by `purescale-web`, kept as fallbacks when an upstream download URL is unavailable or rate-limited.

When downloading a model in the app, the client fetches from the primary URL first and falls back to `/models/<filename>.onnx`. `zero_dce.onnx` loads directly from a lazy-loaded module (`src/neural/zeroDceEmbedded.ts`) or `/models/zero_dce.onnx` because the upstream repository splits weights into an external `.onnx.data` file.

| Model Key | Filename | Native Scale | Size | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `photo` | `realesr-general-x4v3.onnx` | 4× | 4.87 MB | Dynamic H×W |
| `span` | `4xPurePhoto-Span.onnx` | 4× | 1.72 MB | Dynamic H×W |
| `nomos4x` | `4xNomos2_hq_mosr_fp32.onnx` | 4× | 17.29 MB | Dynamic H×W |
| `ultrasharp` | `4x-UltraSharpV2_Lite_fp32_op17.onnx` | 4× | 29.91 MB | Dynamic H×W |
| `realplksr` | `realplksr-x4.onnx` | 4× | 29.71 MB | Fixed `256×256` tiles |
| `span2x` | `2x-spanx2-ch48.onnx` | 2× | 1.66 MB | Dynamic H×W |
| `nomos2x` | `2xNomosUni_compact_otf_medium.onnx` | 2× | 2.41 MB | Dynamic H×W |
| `anime` | `RealESR-AnimeVideo-v3_x4.onnx` | 4× | 2.50 MB | Dynamic H×W |
| `animesharp2x` | `2x-AnimeSharpV2_MoSR_Sharp_fp32.onnx` | 2× | 17.40 MB | Dynamic H×W |
| `manga` | `2x_MangaJaNai_1400p_V1_ESRGAN_70k.onnx` | 2× | 67.19 MB | Even H×W required (reflect-padded) |
| `manga4x` | `4x_MangaJaNai_1400p_V1_ESRGAN_105k.onnx` | 4× | 67.17 MB | Dynamic H×W |
| `yunet` | `face_detection_yunet_2023mar.onnx` | 1× | 233 KB | Fixed `640×640` letterbox |
| `zerodce` | `zero_dce.onnx` | 1× | 106 KB | Self-contained; dims divisible by `12` |
