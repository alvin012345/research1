"""Aggregates multi-seed PhysCoT-3D evaluation JSONs in results/{out_version}/{dataset}/
into Markdown and ready-to-paste IEEEtran LaTeX tables inside results/{out_version}/:
  - v3   + synth -> RESULTS_SYNTH_V3.md & table_synth_v3.tex
  - v3   + utd   -> RESULTS_UTD.md      & table_utd.tex
  - v3_1 + utd   -> RESULTS_UTD_V3_1.md & table_utd_v3_1.tex
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from physcot3d import METHODS

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ["clean", "se3_rotated", "noisy", "dropout"]
METHOD_DESC = {
    "NonLLM": "Tokenizer(kin+rel) + LPS (no LLM)",
    "NonLLM_Robust": "Smoothed Tokenizer + LPS (no LLM, aug)",
    "NonLLM_Canon": "Body-Canon + Joint-Order Tok + LPS (no LLM)",
    "A": "Direct projection (XYZ+t, w=128)",
    "A_matched": "Direct projection (param-matched)",
    "B": "Geometry-augmented (+ relations)",
    "C": "Kinematics-aware (+ v, a)",
    "C_Robust": "Smoothed Kinematics (+ aug)",
    "C_Canon": "Body-Canon + Joint-Order Kinematics (+ aug)",
    "D": "LPS (postfixed, task loss only)",
    "D_Canon": "Body-Canon + Joint-Order + Post-LPS",
    "PhysCoT": "LPS + Physics/Orth/SE(3) supervision",
    "PhysCoT_Robust": "Smoothed LPS + Physics/Orth/SE(3) (+ aug)",
    "PhysCoT_LoRA": "PhysCoT_Robust + LoRA (r=4, c_attn)",
    "PhysCoT_Canon": "Body-Canon + Post-LPS + Physics/Orth/SE(3)",
    "PhysCoT_Canon_LoRA": "PhysCoT_Canon + LoRA (r=4, c_attn)",
}
LATEX_NAME = {
    "NonLLM": "Non-LLM (Tok+LPS)",
    "NonLLM_Robust": "Non-LLM$_{\\text{Robust}}$",
    "NonLLM_Canon": "Non-LLM$_{\\text{Canon}}$",
    "A": "Method A (XYZ+$t$)",
    "A_matched": "Method A$_{\\text{matched}}$",
    "B": "Method B (+Relations)",
    "C": "Method C (+Kinematics)",
    "C_Robust": "Method C$_{\\text{Robust}}$",
    "C_Canon": "Method C$_{\\text{Canon}}$",
    "D": "Method D (+Post-LPS)",
    "D_Canon": "Method D$_{\\text{Canon}}$",
    "PhysCoT": "PhysCoT-3D",
    "PhysCoT_Robust": "\\textbf{PhysCoT-3D$_{\\text{Robust}}$}",
    "PhysCoT_LoRA": "\\textbf{PhysCoT-3D$_{\\text{LoRA}}$}",
    "PhysCoT_Canon": "\\textbf{PhysCoT-3D$_{\\text{Canon}}$}",
    "PhysCoT_Canon_LoRA": "\\textbf{PhysCoT-3D$_{\\text{Canon+LoRA}}$}",
}


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0
    return mean, std


def _fmt_pct(mean: float, std: float, bold: bool = False) -> str:
    s = f"{mean * 100:.1f} $\\pm$ {std * 100:.1f}"
    return f"\\textbf{{{s}}}" if bold else s


def generate_report(dataset: str, out_version: str = "v3") -> None:
    out_root = ROOT / "results" / out_version
    eval_dir = out_root / dataset
    out_root.mkdir(parents=True, exist_ok=True)

    by_method: Dict[str, List[Dict]] = defaultdict(list)
    for path in sorted(eval_dir.glob("eval_*_s*.json")):
        rec = json.loads(path.read_text())
        by_method[rec["method"]].append(rec)

    present_methods = [m for m in METHODS if m in by_method]
    if not present_methods:
        raise FileNotFoundError(f"No eval_*_s*.json files found in {eval_dir}")

    summary = {}
    for m in present_methods:
        recs = by_method[m]
        summary[m] = {
            "n_seeds": len(recs),
            "n_trainable_params": int(recs[0]["n_trainable_params"]),
            "latency_ms": _mean_std([r["latency_ms_per_sample"] for r in recs]),
            "peak_vram_mb": _mean_std([r["peak_vram_mb"] for r in recs]),
            "se3_agreement": _mean_std([r["se3_pred_agreement"] for r in recs]),
            "splits": {sp: _mean_std([r["splits"][sp]["accuracy"] for r in recs]) for sp in SPLITS},
            "clean_f1": _mean_std([r["splits"]["clean"]["macro_f1"] for r in recs]),
        }

    best_per_split = {sp: max(summary[m]["splits"][sp][0] for m in present_methods) for sp in SPLITS}

    if out_version == "v3_1" and dataset == "utd":
        title = "# PhysCoT-3D v3.1 UTD-MHAD 27-Class 3D Skeleton Results"
        subtitle = "Body-frame SO(3) canonicalization + joint-order-preserving Conv1D + auxiliary warmup (`seed=7` even-subject test)."
        md_name, tex_name = "RESULTS_UTD_V3_1.md", "table_utd_v3_1.tex"
        caption = "UTD-MHAD 27-Class 20-Joint Skeleton Action Recognition v3.1 (Mean $\\pm$ SD across Seeds, \\% Accuracy)"
        label = "tab:utd_v3_1"
    elif dataset == "synth":
        title = f"# PhysCoT-3D {out_version} Synthetic-3D Benchmark Results"
        subtitle = "Smoothed kinematics + noise/dropout augmentation + isolated single-model Peak VRAM (`seed=7`)."
        md_name, tex_name = f"RESULTS_SYNTH_{out_version.upper()}.md", f"table_synth_{out_version}.tex"
        caption = "Synthetic 3D Motion-Primitive Robust Ablation (Mean $\\pm$ SD across Seeds, \\% Accuracy)"
        label = f"tab:synth_{out_version}"
    else:
        title = f"# PhysCoT-3D {out_version} UTD-MHAD 27-Class 3D Skeleton Results"
        subtitle = "Subject-disjoint test split (even subjects {2,4,6,8}), 20-joint Kinect v1 skeletons."
        md_name, tex_name = "RESULTS_UTD.md", "table_utd.tex"
        caption = "UTD-MHAD 27-Class 20-Joint Skeleton Action Recognition (Mean $\\pm$ SD across Seeds, \\% Accuracy)"
        label = f"tab:utd_{out_version}"

    md_lines = [
        title,
        "",
        subtitle,
        "",
        "| Method | Description | Seeds | Trainable Params | Clean Acc | SE(3) Rot Acc | Noisy Acc | Dropout Acc | SE(3) Agree | Macro-F1 | Latency (ms/sample) | Peak VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in present_methods:
        st = summary[m]
        sp_cells = [f"{st['splits'][sp][0] * 100:.1f}% +/- {st['splits'][sp][1] * 100:.1f}%" for sp in SPLITS]
        ag_m, ag_s = st["se3_agreement"]
        f1_m, f1_s = st["clean_f1"]
        lat_m, lat_s = st["latency_ms"]
        vram_m, _ = st["peak_vram_mb"]
        md_lines.append(
            f"| {m} | {METHOD_DESC[m]} | {st['n_seeds']} | {st['n_trainable_params']:,} "
            f"| {' | '.join(sp_cells)} | {ag_m * 100:.1f}% +/- {ag_s * 100:.1f}% "
            f"| {f1_m * 100:.1f}% +/- {f1_s * 100:.1f}% | {lat_m:.3f} +/- {lat_s:.3f} | {vram_m:.1f} |"
        )

    md_path = out_root / md_name
    md_path.write_text("\n".join(md_lines) + "\n")

    tex_lines = [
        f"% Ready-to-paste IEEEtran table generated by physcot3d.report (--out-version {out_version} --dataset {dataset})",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\small",
        "\\begin{tabular}{lrccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Trainable} & \\textbf{Clean} & \\textbf{SE(3)-Rot} & \\textbf{Noisy} & \\textbf{Dropout} & \\textbf{SE(3) Agree} & \\textbf{ms/sample} & \\textbf{VRAM (MB)} \\\\",
        "\\midrule",
    ]
    for m in present_methods:
        st = summary[m]
        cells = []
        for sp in SPLITS:
            mean, std = st["splits"][sp]
            is_best = abs(mean - best_per_split[sp]) < 1e-6
            cells.append(_fmt_pct(mean, std, bold=is_best))
        ag_m, ag_s = st["se3_agreement"]
        lat_m, _ = st["latency_ms"]
        vram_m, _ = st["peak_vram_mb"]
        params_k = f"{st['n_trainable_params'] / 1000:.1f}K"
        tex_lines.append(
            f"{LATEX_NAME[m]} & {params_k} & {' & '.join(cells)} & {ag_m * 100:.1f} $\\pm$ {ag_s * 100:.1f} & {lat_m:.2f} & {vram_m:.0f} \\\\"
        )
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    tex_path = out_root / tex_name
    tex_path.write_text("\n".join(tex_lines) + "\n")
    print(f"wrote {md_path} and {tex_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synth", choices=["synth", "utd"])
    ap.add_argument("--out-version", type=str, default="v3")
    args = ap.parse_args()
    generate_report(args.dataset, args.out_version)


if __name__ == "__main__":
    main()
