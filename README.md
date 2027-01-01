**English** · [Português (Brasil)](./README.pt-BR.md)

# SilenceArc

![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![C++](https://img.shields.io/badge/C%2B%2B-20-blue)
![Platform](https://img.shields.io/badge/platform-Windows-lightgrey)
![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20(SYCL%20%2F%20Level--Zero%20V2)-0071C5)

Real-time **DeepFilterNet3** neural noise suppression running **100% GPU-resident** on Intel Arc GPUs via **SYCL Command Graph**, **Level-Zero V2**, **oneDNN**, and **oneMKL** — no OpenVINO, no ONNX Runtime.

> **Think RTX Voice / NVIDIA Broadcast, built natively for Intel Arc.**

![SilenceArc Demo](./docs/media/silencearc_demo.gif)

## Verified Benchmarks — Intel Arc B580

Measured with `build\PipelineLatencyBench.exe` (warmup ≥ 2,000 frames & ≥ 3 s, 10,000 measured frames, 48 kHz / 480-sample hop = 10 ms real-time budget):

| Build | Backend | Graph | `avg` | `p50` | `p99` | `max` | `RTF` | Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`master` `2129d83`) | default | OFF | 3.863 ms | 4.232 ms | 4.850 ms | 6.202 ms | 0.3863 | 1.0× |
| Local before (`master` `07d6666`) | default | OFF | 2.593 ms | 2.422 ms | 4.349 ms | 33.547 ms | 0.2593 | 1.5× |
| **Turbo (raw DF3, FP32)** | Level-Zero V2 | **ON** | **0.257 ms** | **0.246 ms** | **0.350 ms** | **0.653 ms** | **0.0257** | **15.0×** |
| **Turbo (Qualidade Pro, FP32)** | Level-Zero V2 | **ON** | **0.297 ms** | **0.279 ms** | **0.473 ms** | **0.826 ms** | **0.0297** | **13.0×** |

- **Process VRAM (DXGI `IDXGIAdapter3`):** **`~106 MB`** (< 0.9% of 12 GB on Arc B580) · `0 MB` delta across 10× lifecycle create/destroy · `0.31 MB` across 60,000-frame soak.
- **CPU Fallback:** `DeepFilterAdapter` (`df.dll`, vendored Rust/`tract`) remains available automatically when no Arc GPU is present.

## What's Inside

- **Single SYCL Command Graph (`SyclEngine` + `Df3Net`):**
  - BatchNorm folding (eliminates 15 BN primitives & 60 buffers).
  - oneDNN post-ops fusion (`Conv`/`GroupedLinear` + `ReLU`/`Sigmoid`/`BinaryAdd`).
  - Zero-cost `NCHW↔TNC` views (`N=1, T=1`).
  - GPU-resident STFT/ISTFT, ERB/DF EMA normalization, and rolling `c0_history` — **1 submission & 1 `.wait()` per frame**.
- **Qualidade Pro (near-zero overhead):**
  - Official DF3 perceptual post-filter (`pf_beta`).
  - Neural Local SNR soft-gate via `enc.lsnr_fc` (120 ms hangover + smooth release, -40 dB floor).
  - 95 Hz 2nd-order Butterworth high-pass filter (-12 dB/oct, fan/desk rumble removal).
  - Chronological DF3 FIR & phase-aligned `X(t-2)` ERB mask, post-filter, and dry mix (matches `tract.rs`).
  - Safe silence-freeze (`-100 dBFS`) & EMA floors (`erb_mean [-90, 0]`, `df_var >= 1e-4`) so long silence never cuts out quiet microphones.
  - Input Pre-Gain (`0..+24 dB`) & Output **Sound Booster** (`0..+24 dB`) with smooth soft-limiter (`±0.98`).
- **Broadcast-style UI & Virtual Mic:**
  - `Segoe UI` dark Intel Arc interface with presets (`Suave` / `Equilibrado` / `Forte`).
  - **`Ouvir minha voz (Teste A/B)`** live headphone monitoring.
  - **1-click VB-Cable Virtual Mic** installer (`Instalar Mic Virtual (1 clique)`) + auto-detection (`CABLE Input` → `CABLE Output` in Discord/OBS/Meet). No Test Signing, Secure Boot stays ON.
  - Optional **2nd channel** for cleaning incoming call audio.
  - Automatic `config.json` persistence & system tray mode.
- **CLI Modes:**
  - `.\run.bat --headless-check`
  - `.\run.bat --denoise-wav input.wav output.wav`
  - `.\run.bat --install-virtual-mic`
  - Env overrides: `SILENCEARC_FP16=1`, `SILENCEARC_NO_GRAPH=1`, `SILENCEARC_VERBOSE=1`.

## Quickstart (Windows)

**Prebuilt Release:** Download `SilenceArc-v0.1-win64-intel-arc.zip` from [v0.1.0 Release](https://github.com/FellypeMelo/SilenceArc/releases/tag/v0.1.0), extract, and run `.\run.bat` (requires Intel oneAPI runtime + Intel Arc driver).

**Prerequisites (Build from source):** Intel Arc GPU, Intel oneAPI Base Toolkit (2024.0+, tested on 2026.1), Level Zero SDK, Visual Studio Build Tools / Community (CMake + Ninja).

```powershell
git clone https://github.com/FellypeMelo/SilenceArc.git
cd SilenceArc

# Build Release + run all 18 tests
.\scripts\build.ps1 -Config Release -RunTests

# Launch (auto-configures oneAPI DLL PATH)
.\run.bat
```

## Live Setup (Discord / OBS / Meet)
1. Launch `.\run.bat`.
2. Click **`Instalar Mic Virtual (1 clique)`** (installs signed `VB-Audio Virtual Cable` via `winget`), then **`Ja instalei - Atualizar`**.
3. Select **`CABLE Output (VB-Audio Virtual Cable)`** as your microphone in Discord, OBS, Teams, or Meet.

## Verification

18/18 CTest targets pass on Intel Arc B580 with **0 compiler warnings** (`-Wall -Wextra`):
- `GpuDirectTest` (enforces `level_zero` + Arc GPU + Command Graph + `0` determinism diff)
- `KernelCorrectnessTest` (raw DF3 golden `max_abs = 6.04e-07`, `rmse = 3.07e-08`)
- `E2EProductionAudioTest` (4-noise × 5-SNR matrix, 7 non-aligned WASAPI chunk sizes, control transitions, group delay `30 ms`, Pro Quality, 30 s silence recovery, Sound Booster soft-limiter)
- `E2EProductionReliabilityTest` (real CLI subprocess E2E, Graph vs Eager `max_abs = 0`, FP16 vs FP32 `rmse = 1e-5`, 10× lifecycle VRAM leak `0 MB`, 25× chaos start/stop, 5 s RT GPU-in-the-loop `dropped = 0`, `p99 < 1 ms`)
- `GpuStressTest` (60,000-frame / 10-min audio soak + pathological inputs + DXGI VRAM leak check)
- `PipelineLatencyBench`, `BackendParityTest`, `AudioEngineTest`, `AttenuationLimitTest`, `AudioMetricsTest`, etc.

See [docs/BENCHMARKS.md](./docs/BENCHMARKS.md) and [STATE.md](./STATE.md) for full details.

## License

Apache License 2.0 — see [LICENSE](./LICENSE). Vendored `DeepFilterNet/` and `third_party/miniaudio/` carry their respective upstream licenses.
