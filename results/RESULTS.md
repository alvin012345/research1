# PhysCoT-3D Pilot Results

Small-scale single-GPU pilot on synthetic motion-primitive classification (6 classes, frozen GPT-2-small backbone, tokenizer/LPS/classifier trainable only). This validates the Method A vs. Method D pipeline described in `physcot3d.tex` Sec. IV/VIII; it is **not** the full multi-domain, multi-baseline study the paper specifies as future work.

| Method | Description | Trainable params | Test accuracy | Best val accuracy |
|---|---|---|---|---|
| A | Direct projection (XYZ + t) | 104,326 | 0.713 | 0.733 |
| D | Latent Physical Scratchpad (+ kinematics + relations + LPS) | 9,563,270 | 0.980 | 0.978 |

## H2 check (LPS vs. direct projection)
Method D test accuracy (0.980) vs. Method A (0.713) on this pilot task: H2 is **supported** by this single run. A single synthetic pilot run is not sufficient to confirm or reject H2 in general — the paper's ablation matrix (Sec. VIII) requires multiple seeds, real (not only synthetic) data, and the full task suite before any claim can be made.

### Method A per-class test accuracy
- constant_velocity: 0.207
- uniform_acceleration: 0.840
- uniform_deceleration: 0.773
- circular: 0.913
- approach_retreat: 1.000
- piecewise: 0.547

### Method D per-class test accuracy
- constant_velocity: 1.000
- uniform_acceleration: 1.000
- uniform_deceleration: 0.980
- circular: 0.987
- approach_retreat: 1.000
- piecewise: 0.913
