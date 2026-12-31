# PhysCoT-3D v2 Synthetic Benchmark Results

Multi-seed evaluation across Clean, SE(3)-Rotated, Noisy (`std=0.08`), and Frame-Dropout (`15%`) held-out test splits (`seed=7`), comparing capacity-matched and causal-fixed variants.

| Method | Description | Seeds | Trainable Params | Clean Acc | SE(3) Rot Acc | Noisy Acc | Dropout Acc | SE(3) Agree | Latency (ms/sample) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NonLLM | Tokenizer(kin+rel) + LPS (no LLM) | 3 | 568,582 | 99.4% +/- 0.3% | 99.1% +/- 0.5% | 18.5% +/- 0.1% | 87.7% +/- 1.3% | 98.9% +/- 0.7% | 0.051 +/- 0.001 | 2408.5 |
| A | Direct projection (XYZ+t, w=128) | 3 | 104,326 | 80.7% +/- 7.0% | 57.5% +/- 5.9% | 79.9% +/- 6.8% | 80.1% +/- 6.8% | 58.3% +/- 3.7% | 2.364 +/- 0.056 | 1233.8 |
| A_matched | Direct projection (param-matched) | 3 | 575,083 | 85.9% +/- 0.4% | 61.3% +/- 0.4% | 84.0% +/- 0.2% | 85.5% +/- 0.2% | 60.3% +/- 2.1% | 2.204 +/- 0.103 | 759.2 |
| B | Geometry-augmented (+ relations) | 3 | 104,710 | 99.1% +/- 0.2% | 92.6% +/- 1.7% | 43.6% +/- 3.3% | 95.1% +/- 2.2% | 92.7% +/- 1.4% | 2.206 +/- 0.020 | 1709.7 |
| C | Kinematics-aware (+ v, a) | 3 | 105,094 | 99.2% +/- 0.5% | 96.7% +/- 1.3% | 17.2% +/- 0.4% | 94.9% +/- 0.7% | 96.7% +/- 1.2% | 2.208 +/- 0.031 | 2185.5 |
| D | LPS (postfixed, task loss only) | 3 | 568,582 | 99.0% +/- 0.5% | 98.8% +/- 0.7% | 17.6% +/- 0.8% | 88.0% +/- 1.0% | 98.6% +/- 0.6% | 2.601 +/- 0.005 | 2716.1 |
| PhysCoT | LPS + Physics/Orth/SE(3) supervision | 3 | 574,734 | 98.8% +/- 0.3% | 99.2% +/- 0.4% | 18.3% +/- 1.1% | 87.6% +/- 2.3% | 99.0% +/- 0.4% | 2.546 +/- 0.016 | 3211.4 |

## Key Controlled Comparisons
- **Capacity-matched check (PhysCoT vs. A_matched):** PhysCoT (574,734 params) achieves 98.8% clean / 99.2% SE(3)-rotated vs. A_matched (575,083 params) 85.9% clean / 61.3% SE(3)-rotated.
- **Physics + SE(3) supervision gain (PhysCoT vs. D):** SE(3)-rotated accuracy 99.2% vs. 98.8%; prediction agreement 99.0% vs. 98.6%.
- **Frozen LLM reasoning contribution (PhysCoT vs. NonLLM):** Clean 98.8% vs. 99.4%; Noisy 18.3% vs. 18.5%.
