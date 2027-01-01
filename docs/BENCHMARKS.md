# BENCHMARKS — SilenceArc

Hardware de teste: **Intel(R) Arc(TM) B580 Graphics** (`intel_gpu_bmg_g21`, Driver NEO `32.0.101.9261` / Level-Zero V2 `1.18.40674+3`, oneAPI `2026.1.0`).
Como medir: `.\build\PipelineLatencyBench.exe` (warmup ≥2.000 frames E ≥3 s, 10.000 frames medidos). Budget RT: `10,0 ms` (hop 480 @ 48 kHz).

## Per-frame (`ProcessFrame` / `sycl_process`)

| Data | Branch / Commit | Backend | Precision | Graph | avg ms | p50 ms | p90 ms | p99 ms | max ms | RTF | Speedup vs `2129d83` |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-07-07 | `master` (`2129d83`, ref audit) | default | FP32 | OFF | 3.863 | 4.232 | 4.462 | 4.850 | 6.202 | 0.3863 | 1.0× |
| 2027-01-01 | `master` (`07d6666`, local BEFORE) | default | FP32 | OFF | 2.593 | 2.422 | 3.359 | 4.349 | 33.547 | 0.2593 | 1.5× |
| 2027-01-01 | `feat/silencearc-turbo` (eager) | Level-Zero V2 | FP16 | OFF | 1.618 | 1.516 | 1.872 | 3.013 | 4.999 | 0.1618 | 2.4× |
| 2027-01-01 | `feat/silencearc-turbo` | Level-Zero V2 | FP16 | ON | 0.308 | 0.293 | 0.362 | 0.428 | 0.595 | 0.0308 | 12.5× |
| 2027-01-01 | `feat/silencearc-turbo` (raw DF3) | **Level-Zero V2** | **FP32** | **ON** | **0.257** | **0.246** | **0.297** | **0.350** | **0.653** | **0.0257** | **15.0×** |
| 2027-01-01 | `feat/silencearc-turbo` (**Qualidade Pro**) | **Level-Zero V2** | **FP32** | **ON** | **0.297** | **0.279** | **0.353** | **0.473** | **0.826** | **0.0297** | **13.0×** |

## Compactação de Código (`src/` + `include/`)

| Métrica | Antes (`master` `07d6666`) | Depois (`feat/silencearc-turbo`) | Variação |
|---|---:|---:|---:|
| Arquivos de produção | 35 | 19 | **-45,7%** |
| Linhas de produção (LOC) | 3.936 | 1.939 | **-50,7%** |

## Paridade, Estresse & Tempo Real (Arc B580)

| Teste | Métrica | Resultado |
|---|---|---|
| `KernelCorrectnessTest` | FP32+Graph vs golden pré-refactor (`No-Noise.wav`) | `max_abs_diff = 6.04e-07`, `rmse = 3.07e-08` |
| `GpuDirectTest` | Determinismo pós-`Reset()` | `max_diff = 0` (bit-exact) |
| `E2EProductionReliabilityTest` | CLI `Graph ON` vs `Graph OFF` | `max_abs_diff = 0` (bit-exact) |
| `E2EProductionReliabilityTest` | CLI `FP16+Graph` vs `FP32+Graph` | `rmse = 9.83e-06` |
| `GpuStressTest` | Soak 60.000 frames (10 min áudio) + 50× `Reset()` | `bad = 0`, `vram delta = 0 MB` (`19,4 s`) |
| `E2EProductionReliabilityTest` | 10× lifecycle create/destroy | `vram delta = 0 MB` |
| `E2EProductionReliabilityTest` | 500 frames RT 10 ms ±2 ms jitter (GPU-in-the-loop) | `dropped = 0`, `e2e p50 = 0.551 ms`, `p99 = 0.916 ms` |
| `AudioEngineTest` | 20.000 frames SPSC lock-free | `dropped = 0`, `e2e p99 = 0.0013 ms` |
| `BackendParityTest` | `No-Noise` / `Low-Noise` / `High-Noise` | `2.44 dB` / `3.50 dB` / `11.73 dB` (CPU: `4.65 dB`) |
