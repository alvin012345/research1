"""Collects results/eval_*.json into results/RESULTS.md. This is a small-scale
single-GPU pilot (synthetic data, GPT-2-small backbone) that exercises the
Method A vs Method D comparison from spec Sec. 4/8; it is evidence toward
H2, not the full study described in the paper (Sec. 14-15 of physcot3d.tex).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHOD_LABEL = {
    "A": "Direct projection (XYZ + t)",
    "B": "Geometry-augmented (+ relations)",
    "C": "Kinematics-aware (+ velocity/acceleration)",
    "D": "Latent Physical Scratchpad (+ kinematics + relations + LPS)",
}


def main():
    rows = []
    for m in ["A", "B", "C", "D"]:
        f = ROOT / "results" / f"eval_{m}.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))

    lines = [
        "# PhysCoT-3D Pilot Results",
        "",
        "Small-scale single-GPU pilot on synthetic motion-primitive classification "
        "(6 classes, frozen GPT-2-small backbone, tokenizer/LPS/classifier trainable only). "
        "This validates the Method A vs. Method D pipeline described in `physcot3d.tex` "
        "Sec. IV/VIII; it is **not** the full multi-domain, multi-baseline study the paper "
        "specifies as future work.",
        "",
        "| Method | Description | Trainable params | Test accuracy | Best val accuracy |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        train_meta = json.loads((ROOT / "results" / "logs" / f"train_{r['method']}.json").read_text())
        lines.append(
            f"| {r['method']} | {METHOD_LABEL[r['method']]} | {train_meta['n_trainable_params']:,} "
            f"| {r['test_accuracy']:.3f} | {r['best_val_acc_at_checkpoint']:.3f} |"
        )

    by_method = {r["method"]: r for r in rows}
    if "A" in by_method and "D" in by_method:
        a_acc, d_acc = by_method["A"]["test_accuracy"], by_method["D"]["test_accuracy"]
        verdict = "supported" if d_acc > a_acc else "not supported"
        lines += [
            "",
            f"## H2 check (LPS vs. direct projection)",
            f"Method D test accuracy ({d_acc:.3f}) vs. Method A ({a_acc:.3f}) on this pilot task: "
            f"H2 is **{verdict}** by this single run. A single synthetic pilot run is not sufficient "
            f"to confirm or reject H2 in general — the paper's ablation matrix (Sec. VIII) requires "
            f"multiple seeds, real (not only synthetic) data, and the full task suite before any "
            f"claim can be made.",
        ]

    for m in ["A", "B", "C", "D"]:
        if m in by_method:
            pc = by_method[m]["per_class_accuracy"]
            lines.append(f"\n### Method {m} per-class test accuracy")
            for cls, acc in pc.items():
                lines.append(f"- {cls}: {acc:.3f}")

    out = ROOT / "results" / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
