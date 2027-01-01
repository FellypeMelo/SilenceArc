[English](./README.md) · **Português (Brasil)**

# SilenceArc

![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![C++](https://img.shields.io/badge/C%2B%2B-20-blue)
![Platform](https://img.shields.io/badge/platform-Windows-lightgrey)
![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20(SYCL%20%2F%20Level--Zero%20V2)-0071C5)

Supressão neural de ruído **DeepFilterNet3** em tempo real rodando **100% na GPU Intel Arc** via **SYCL Command Graph**, **Level-Zero V2**, **oneDNN** e **oneMKL** — sem OpenVINO e sem ONNX Runtime.

> **O equivalente ao RTX Voice / NVIDIA Broadcast, feito nativamente para Intel Arc.**

![SilenceArc Demo](./docs/media/silencearc_demo.gif)

## Benchmarks Verificados — Intel Arc B580

Medido com `build\PipelineLatencyBench.exe` (warmup ≥ 2.000 frames e ≥ 3 s, 10.000 frames medidos, 48 kHz / hop 480 = budget RT de 10 ms):

| Build | Backend | Graph | `avg` | `p50` | `p99` | `max` | `RTF` | Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`master` `2129d83`) | default | OFF | 3,863 ms | 4,232 ms | 4,850 ms | 6,202 ms | 0,3863 | 1,0× |
| Local antes (`master` `07d6666`) | default | OFF | 2,593 ms | 2,422 ms | 4,349 ms | 33,547 ms | 0,2593 | 1,5× |
| **Turbo (DF3 puro, FP32)** | Level-Zero V2 | **ON** | **0,257 ms** | **0,246 ms** | **0,350 ms** | **0,653 ms** | **0,0257** | **15,0×** |
| **Turbo (Qualidade Pro, FP32)** | Level-Zero V2 | **ON** | **0,297 ms** | **0,279 ms** | **0,473 ms** | **0,826 ms** | **0,0297** | **13,0×** |

- **VRAM real do processo (DXGI `IDXGIAdapter3`):** **`~106 MB`** (< 0,9% dos 12 GB da Arc B580) · `0 MB` delta em 10× lifecycle · `0,31 MB` em 60.000 frames.
- **Fallback CPU:** `DeepFilterAdapter` (`df.dll`, Rust/`tract`) continua disponível automaticamente se não houver GPU Arc.

## Destaques

- **1 único SYCL Command Graph (`SyclEngine` + `Df3Net`):**
  - BatchNorm folding (elimina 15 primitivas BN e 60 buffers).
  - Fusão via oneDNN post-ops (`Conv`/`GroupedLinear` + `ReLU`/`Sigmoid`/`BinaryAdd`).
  - Views `NCHW↔TNC` custo zero (`N=1, T=1`).
  - STFT/ISTFT, normalização EMA e `c0_history` 100% na VRAM — **1 submissão e 1 `.wait()` por frame**.
- **Qualidade Pro (~0,04 ms extra):**
  - Post-Filter perceptual oficial do DF3 (`pf_beta`).
  - Gate neural suave via `enc.lsnr_fc` (hangover de 120 ms + release suave, piso -40 dB).
  - Filtro passa-alta **95 Hz Butterworth 2ª ordem (-12 dB/oct)** na entrada (remove ventilador/batida na mesa).
  - FIR DF3 cronológico e alinhamento `X(t-2)` em máscara ERB, post-filter e dry-mix (fiel ao `tract.rs`).
  - Proteção contra silêncio longo (`-100 dBFS` + pisos seguros de EMA `erb_mean [-90, 0]`, `df_var >= 1e-4`).
  - **Ganho de Entrada (`0..+24 dB`)** + **Sound Booster de Saída (`0..+24 dB`)** com **soft-limiter** em `±0,98` (sem distorcer/clipar).
- **UI estilo Broadcast & Mic Virtual fácil (sem Test Signing!):**
  - Interface escura em **Segoe UI** com presets (`Suave` / `Equilibrado` / `Forte`).
  - Botão **`Ouvir minha voz (Teste A/B)`** direto no fone.
  - **`Instalar Mic Virtual (1 clique)`** via `VB-Audio Virtual Cable` assinado pela Microsoft (**Secure Boot ON, anti-cheats 100% ok**).
  - **2º canal opcional** para limpar o áudio de saída da call.
  - Persistência automática em `config.json` e bandeja do sistema.
- **Modos CLI:**
  - `.\run.bat --headless-check`
  - `.\run.bat --denoise-wav entrada.wav saida.wav`
  - `.\run.bat --install-virtual-mic`
  - Variáveis opcionais: `SILENCEARC_FP16=1`, `SILENCEARC_NO_GRAPH=1`, `SILENCEARC_VERBOSE=1`.

## Como compilar e rodar (Windows)

**Release pronta:** Baixe `SilenceArc-v0.1-win64-intel-arc.zip` em [Release v0.1.0](https://github.com/FellypeMelo/SilenceArc/releases/tag/v0.1.0), extraia e rode `.\run.bat` (requer runtime Intel oneAPI + driver Intel Arc).

**Pré-requisitos (compilar do código):** GPU Intel Arc, Intel oneAPI Base Toolkit (2024.0+, testado na 2026.1), Level Zero SDK, Visual Studio Build Tools / Community (CMake + Ninja).

```powershell
git clone https://github.com/FellypeMelo/SilenceArc.git
cd SilenceArc

# Compilar Release + rodar todos os 18 testes
.\scripts\build.ps1 -Config Release -RunTests

# Abrir (injeta DLLs do oneAPI no PATH automaticamente)
.\run.bat
```

## Uso ao vivo (Discord / OBS / Meet)
1. Abra `.\run.bat`.
2. Clique em **`Instalar Mic Virtual (1 clique)`** (instala `VB-Audio Virtual Cable` via `winget`), depois **`Ja instalei - Atualizar`**.
3. No Discord, OBS, Teams ou Meet, escolha **`CABLE Output (VB-Audio Virtual Cable)`** como microfone.

## Validação

**18/18 testes CTest verdes** na Intel Arc B580 com **0 warnings** (`-Wall -Wextra`), cobrindo execução direta Level-Zero V2, paridade bit-close contra golden (`6,04e-07`), matriz multi-ruído/SNR, 7 tamanhos de chunk WASAPI, recuperação após 30 s de silêncio, Sound Booster/soft-limiter, 60.000 frames soak (10 min áudio), 10× lifecycle VRAM leak (`0 MB`), CLI real e 5 s RT GPU-in-the-loop (`dropped = 0`, `p99 < 1 ms`).

Veja [docs/BENCHMARKS.md](./docs/BENCHMARKS.md) e [STATE.md](./STATE.md).

## Licença

Apache License 2.0 — veja [LICENSE](./LICENSE). `DeepFilterNet/` e `third_party/miniaudio/` mantêm suas licenças originais.
