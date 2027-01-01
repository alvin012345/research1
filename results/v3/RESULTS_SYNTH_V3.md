# PhysCoT-3D v3 Synthetic-3D Benchmark Results

Smoothed kinematics + noise/dropout augmentation + isolated single-model Peak VRAM (`seed=7`).

| Method | Description | Seeds | Trainable Params | Clean Acc | SE(3) Rot Acc | Noisy Acc | Dropout Acc | SE(3) Agree | Macro-F1 | Latency (ms/sample) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NonLLM_Robust | Smoothed Tokenizer + LPS (no LLM, aug) | 3 | 568,582 | 99.0% +/- 0.4% | 94.0% +/- 1.5% | 95.7% +/- 2.1% | 98.8% +/- 0.5% | 94.0% +/- 1.8% | 99.0% +/- 0.4% | 0.055 +/- 0.000 | 25.0 |
| A_matched | Direct projection (param-matched) | 3 | 575,083 | 83.5% +/- 1.5% | 59.5% +/- 1.7% | 83.0% +/- 1.4% | 83.4% +/- 1.4% | 59.9% +/- 3.4% | 83.0% +/- 1.4% | 1.677 +/- 0.012 | 759.5 |
| C_Robust | Smoothed Kinematics (+ aug) | 3 | 105,094 | 98.4% +/- 0.6% | 89.9% +/- 0.5% | 91.7% +/- 1.7% | 98.4% +/- 0.6% | 89.2% +/- 0.1% | 98.4% +/- 0.6% | 1.713 +/- 0.008 | 755.5 |
| D | LPS (postfixed, task loss only) | 3 | 568,582 | 99.3% +/- 0.4% | 99.1% +/- 0.4% | 18.1% +/- 1.8% | 88.4% +/- 1.3% | 99.0% +/- 0.4% | 99.3% +/- 0.4% | 2.028 +/- 0.031 | 810.2 |
| PhysCoT_Robust | Smoothed LPS + Physics/Orth/SE(3) (+ aug) | 3 | 574,734 | 99.8% +/- 0.1% | 99.7% +/- 0.1% | 95.7% +/- 2.4% | 99.6% +/- 0.2% | 99.9% +/- 0.1% | 99.8% +/- 0.1% | 2.167 +/- 0.029 | 818.6 |
| PhysCoT_LoRA | PhysCoT_Robust + LoRA (r=4, c_attn) | 3 | 722,190 | 99.4% +/- 0.6% | 99.4% +/- 0.2% | 96.3% +/- 2.2% | 99.4% +/- 0.6% | 99.2% +/- 0.6% | 99.4% +/- 0.6% | 2.195 +/- 0.018 | 820.0 |
