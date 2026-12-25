# Contributing

Contributions to `purescale-web` are welcome. The app runs entirely client-side with TypeScript and React.

## Setup

Prerequisites: Node.js 20+ (22 LTS recommended) and npm (or Bun).

```bash
git clone https://github.com/Barybht/purescale-web.git
cd purescale-web
npm install
npm run dev
```

Before opening a PR, run both checks:

```bash
npm run lint
npm run build
```

## Common Changes

### Presets (`src/types/purescale.ts`)
1. Add or edit parameter overrides in `PRESETS`.
2. Update `PRESET_SUMMARIES` with a short description shown in the Profiles tab.
3. Keep neural-only fields managed by `getPresetConfig` / `reconcileConfigWithModels` so presets continue working in PureDSP mode without downloads.

### DSP Stages (`src/dsp/`)
- Use typed arrays (`Float32Array` / `Uint8ClampedArray`) and separable or single-pass kernels.
- Yield with `nextFrame` / `checkCancelled` inside `src/dsp/pipeline.ts` so long runs stay responsive and cancellable.
- Release temporary buffers and avoid storing per-image state globally.

### ONNX Models & Worker (`src/neural/`)
- Register models in `MODEL_REGISTRY` (`src/neural/models.ts`) with accurate `approxBytes`, `scale`, `license`, and `description`.
- Gate dependent UI controls in `src/App.tsx` until the model is cached or imported.
- Keep session creation and inference inside `src/neural/ortWorker.ts`, dispose tensors in `finally`, and transfer typed array buffers instead of cloning when possible.

### UI (`src/App.tsx`, `src/components/`)
- Provide concise `hint` and `helpText` for new user-facing controls.
- Verify desktop (`> 1120px`), tablet (`860px`), and phone (`390px`) breakpoints in dark and light themes.

## PR Checklist

- [ ] `npm run lint` passes
- [ ] `npm run build` succeeds and copies `dist/ort/` runtime assets
- [ ] No server calls or image uploads
- [ ] New controls include `hint` and `helpText`
- [ ] Tested on desktop and mobile widths in dark and light themes
