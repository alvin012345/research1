# PhysCoT-3D v3 Physical Consistency Verifier & Counterfactual Benchmark

| Method | Clean Contradict | SE(3) Contradict | Noisy Contradict | Noisy Flag Prec / Rec | Entropy AUROC | Verifier+LPS AUROC | Verifier+LPS F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NonLLM_Robust | 0.1% | 0.9% | 7.5% | 3.9% / 9.2% | 0.656 | 0.906 | 0.892 |
| A_matched | 3.0% | 12.7% | 9.2% | 39.2% / 21.3% | 0.594 | 0.916 | 0.909 |
| C_Robust | 0.3% | 3.3% | 8.4% | 12.8% / 13.2% | 0.721 | 0.886 | 0.862 |
| D | 0.2% | 0.1% | 8.0% | 84.4% / 8.3% | 0.688 | 0.855 | 0.819 |
| PhysCoT_Robust | 0.1% | 0.1% | 7.6% | 4.9% / 11.6% | 0.521 | 0.992 | 0.960 |
| PhysCoT_LoRA | 0.1% | 0.1% | 7.5% | 1.9% / 2.9% | 0.546 | 0.990 | 0.958 |
