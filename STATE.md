# STATE — SilenceArc

Data: 2027-01-01 · branch `feat/silencearc-turbo`

## Estado
- **Pronto para uso ao vivo** na Intel Arc B580 via [run.bat](file:///E:/Projetos/SilenceArc/run.bat) (auto-configura DLLs oneAPI).
- **Motor GPU 100% residente:** `SyclEngine` + `Df3Net` sobre **Level-Zero V2**, **FP32**, **SYCL Command Graph** (1 submissão e 1 `.wait()` por frame), BatchNorm folding, oneDNN post-ops, zero reorders `NCHW↔TNC` identidade, e `c0_history` / EMA / DF norm 100% na VRAM.
- **Performance (Arc B580, 10k frames):** `avg=0.257 ms | p50=0.246 ms | p99=0.350 ms | max=0.653 ms | RTF=0.0257` (**15,0× vs `master` `2129d83`**, **10,1× vs local `07d6666`**).
- **Compactação:** `35 arquivos / 3.936 LOC` → **`19 arquivos / 2.003 LOC` (-49,1% LOC, inclui UI Broadcast + 2º canal + config.json + VB-Cable)**, **0 warnings** (`-Wall -Wextra`).
- **Testes:** **18/18 verdes** (`E2EProductionAudioTest`, `E2EProductionReliabilityTest`, `GpuStressTest` 60k frames, `GpuDirectTest`, `KernelCorrectnessTest`, `BackendParityTest`, `AudioEngineTest`, `PipelineLatencyBench`…).
- **Áudio RT & Mic Virtual:** SPSC lock-free (`AudioEngine`) + worker `TIME_CRITICAL` + RMS real + `SetAttenuationLimit` GPU + detecção automática de `VB-Audio Virtual Cable` e botão **`Criar Mic Virtual (Auto)`** (`scripts/setup_virtual_mic.ps1`).
- **CLI:** `--headless-check`, `--denoise-wav <in.wav> <out.wav>`, `--install-virtual-mic`.
- **Flags env opcionais:** `SILENCEARC_FP16=1`, `SILENCEARC_NO_GRAPH=1`, `SILENCEARC_VERBOSE=1`.

## Como usar ao vivo
1. Abrir `run.bat`.
2. Clicar `Criar Mic Virtual (Auto)` (instala `VB-Audio.Cable` via `winget` com UAC) → `Atualizar Dispositivos`.
3. No Discord / OBS / Meet, escolher `CABLE Output (VB-Audio Virtual Cable)` como microfone.

## Backlog próximo
1. Testar gravação real do usuário (`tests/samples/user_mic.wav`) via `run.bat --denoise-wav`.
2. Avaliar driver virtual nativo (evitar dependência externa VB-Cable) e AEC/dereverb.
3. Registrar self-hosted runner (oneAPI + Arc) para CI.
