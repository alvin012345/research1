# PhysCoT-3D v3 UTD-MHAD 27-Class 3D Skeleton Results

Subject-disjoint test split (even subjects {2,4,6,8}), 20-joint Kinect v1 skeletons.

| Method | Description | Seeds | Trainable Params | Clean Acc | SE(3) Rot Acc | Noisy Acc | Dropout Acc | SE(3) Agree | Macro-F1 | Latency (ms/sample) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NonLLM_Robust | Smoothed Tokenizer + LPS (no LLM, aug) | 3 | 600,988 | 48.8% +/- 10.3% | 7.0% +/- 1.4% | 45.9% +/- 10.3% | 49.5% +/- 3.3% | 7.9% +/- 2.6% | 46.1% +/- 12.4% | 0.141 +/- 0.002 | 266.7 |
| A | Direct projection (XYZ+t, w=128) | 3 | 136,604 | 12.8% +/- 9.5% | 4.5% +/- 0.5% | 12.4% +/- 8.6% | 11.7% +/- 8.6% | 3.3% +/- 1.5% | 8.6% +/- 7.9% | 1.816 +/- 0.011 | 756.8 |
| A_matched | Direct projection (param-matched) | 3 | 607,361 | 51.2% +/- 10.6% | 3.6% +/- 0.1% | 50.9% +/- 10.7% | 45.5% +/- 7.9% | 4.2% +/- 0.6% | 49.2% +/- 12.0% | 1.956 +/- 0.017 | 760.3 |
| B | Geometry-augmented (+ relations) | 3 | 137,116 | 10.9% +/- 6.3% | 4.3% +/- 0.7% | 6.7% +/- 3.9% | 6.7% +/- 2.7% | 35.9% +/- 55.5% | 5.6% +/- 4.7% | 1.875 +/- 0.010 | 756.8 |
| C_Robust | Smoothed Kinematics (+ aug) | 3 | 137,372 | 30.0% +/- 10.9% | 7.1% +/- 2.3% | 35.5% +/- 7.4% | 39.6% +/- 5.1% | 12.6% +/- 2.3% | 25.2% +/- 12.7% | 1.896 +/- 0.004 | 756.8 |
| D | LPS (postfixed, task loss only) | 3 | 600,988 | 50.9% +/- 9.5% | 18.3% +/- 10.7% | 6.1% +/- 3.0% | 12.2% +/- 15.4% | 21.3% +/- 15.8% | 50.1% +/- 9.5% | 2.228 +/- 0.014 | 810.0 |
| PhysCoT_Robust | Smoothed LPS + Physics/Orth/SE(3) (+ aug) | 3 | 607,140 | 31.4% +/- 20.2% | 22.6% +/- 14.5% | 28.0% +/- 20.6% | 27.6% +/- 17.5% | 49.1% +/- 22.0% | 28.0% +/- 20.0% | 2.352 +/- 0.020 | 817.0 |
| PhysCoT_LoRA | PhysCoT_Robust + LoRA (r=4, c_attn) | 3 | 754,596 | 39.7% +/- 7.6% | 23.8% +/- 7.4% | 39.5% +/- 7.2% | 36.9% +/- 4.8% | 50.8% +/- 5.0% | 35.1% +/- 9.9% | 2.404 +/- 0.015 | 818.4 |
