"""Aggregates multi-seed PhysCoT-3D v2 evaluation JSONs in results/v2/ into:
  - results/v2/RESULTS_V2.md  (Markdown tables + hypothesis diagnostics)
  - results/v2/table_synth.tex (ready-to-paste IEEEtran LaTeX table)
"""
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
    "A": "Direct projection (XYZ+t, w=128)",
    "A_matched": "Direct projection (param-matched)",
    "B": "Geometry-augmented (+ relations)",
    "C": "Kinematics-aware (+ v, a)",
    "D": "LPS (postfixed, task loss only)",
    "PhysCoT": "LPS + Physics/Orth/SE(3) supervision",
}
LATEX_NAME = {
    "NonLLM": "Non-LLM (Tok+LPS)",
    "A": "Method A (XYZ+$t$)",
    "A_matched": "Method A$_{\\text{matched}}$",
    "B": "Method B (+Relations)",
    "C": "Method C (+Kinematics)",
    "D": "Method D (+Post-LPS)",
    "PhysCoT": "\\textbf{PhysCoT-3D (Ours)}",
}


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0
    return mean, std


def _fmt_pct(mean: float, std: float, bold: bool = False) -> str:
    s = f"{mean * 100:.1f} $\\pm$ {std * 100:.1f}"
    return f"\\textbf{{{s}}}" if bold else s


def main() -> None:
    v2_dir = ROOT / "results" / "v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    by_method: Dict[str, List[Dict]] = defaultdict(list)
    for path in sorted(v2_dir.glob("eval_*_s*.json")):
        rec = json.loads(path.read_text())
        by_method[rec["method"]].append(rec)

    present_methods = [m for m in METHODS if m in by_method]
    if not present_methods:
        raise FileNotFoundError(f"No eval_*_s*.json files found in {v2_dir}")

    summary = {}
    for m in present_methods:
        recs = by_method[m]
        summary[m] = {
            "n_seeds": len(recs),
            "n_trainable_params": int(recs[0]["n_trainable_params"]),
            "latency_ms": _mean_std([r["latency_ms_per_sample"] for r in recs]),
            "peak_vram_mb": _mean_std([r["peak_vram_mb"] for r in recs]),
            "se3_agreement": _mean_std([r["se3_pred_agreement"] for r in recs]),
            "splits": {
                sp: _mean_std([r["splits"][sp]["accuracy"] for r in recs])
                for sp in SPLITS
            },
            "clean_f1": _mean_std([r["splits"]["clean"]["macro_f1"] for r in recs]),
        }

    # Best mean accuracy per split for bolding in LaTeX
    best_per_split = {
        sp: max(summary[m]["splits"][sp][0] for m in present_methods)
        for sp in SPLITS
    }

    md_lines = [
        "# PhysCoT-3D v2 Synthetic Benchmark Results",
        "",
        "Multi-seed evaluation across Clean, SE(3)-Rotated, Noisy (`std=0.08`), and Frame-Dropout (`15%`) "
        "held-out test splits (`seed=7`), comparing capacity-matched and causal-fixed variants.",
        "",
        "| Method | Description | Seeds | Trainable Params | Clean Acc | SE(3) Rot Acc | Noisy Acc | Dropout Acc | SE(3) Agree | Latency (ms/sample) | Peak VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in present_methods:
        st = summary[m]
        sp_cells = [
            f"{st['splits'][sp][0] * 100:.1f}% +/- {st['splits'][sp][1] * 100:.1f}%"
            for sp in SPLITS
        ]
        ag_m, ag_s = st["se3_agreement"]
        lat_m, lat_s = st["latency_ms"]
        vram_m, _ = st["peak_vram_mb"]
        md_lines.append(
            f"| {m} | {METHOD_DESC[m]} | {st['n_seeds']} | {st['n_trainable_params']:,} "
            f"| {' | '.join(sp_cells)} | {ag_m * 100:.1f}% +/- {ag_s * 100:.1f}% "
            f"| {lat_m:.3f} +/- {lat_s:.3f} | {vram_m:.1f} |"
        )

    if "A_matched" in summary and "PhysCoT" in summary:
        pc = summary["PhysCoT"]
        am = summary["A_matched"]
        md_lines += [
            "",
            "## Key Controlled Comparisons",
            f"- **Capacity-matched check (PhysCoT vs. A_matched):** "
            f"PhysCoT ({pc['n_trainable_params']:,} params) achieves {pc['splits']['clean'][0]*100:.1f}% clean / "
            f"{pc['splits']['se3_rotated'][0]*100:.1f}% SE(3)-rotated vs. A_matched ({am['n_trainable_params']:,} params) "
            f"{am['splits']['clean'][0]*100:.1f}% clean / {am['splits']['se3_rotated'][0]*100:.1f}% SE(3)-rotated.",
        ]
    if "D" in summary and "PhysCoT" in summary:
        pc = summary["PhysCoT"]
        dm = summary["D"]
        md_lines.append(
            f"- **Physics + SE(3) supervision gain (PhysCoT vs. D):** "
            f"SE(3)-rotated accuracy {pc['splits']['se3_rotated'][0]*100:.1f}% vs. {dm['splits']['se3_rotated'][0]*100:.1f}%; "
            f"prediction agreement {pc['se3_agreement'][0]*100:.1f}% vs. {dm['se3_agreement'][0]*100:.1f}%."
        )
    if "NonLLM" in summary and "PhysCoT" in summary:
        pc = summary["PhysCoT"]
        nl = summary["NonLLM"]
        md_lines.append(
            f"- **Frozen LLM reasoning contribution (PhysCoT vs. NonLLM):** "
            f"Clean {pc['splits']['clean'][0]*100:.1f}% vs. {nl['splits']['clean'][0]*100:.1f}%; "
            f"Noisy {pc['splits']['noisy'][0]*100:.1f}% vs. {nl['splits']['noisy'][0]*100:.1f}%."
        )

    md_path = v2_dir / "RESULTS_V2.md"
    md_path.write_text("\n".join(md_lines) + "\n")

    tex_lines = [
        "% Ready-to-paste IEEEtran table generated by physcot3d.report",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Synthetic 3D Motion-Primitive Controlled Ablation (Mean $\\pm$ SD across Seeds, \\% Accuracy)}",
        "\\label{tab:synth_v2}",
        "\\small",
        "\\begin{tabular}{lrcccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Trainable} & \\textbf{Clean} & \\textbf{SE(3)-Rot} & \\textbf{Noisy} & \\textbf{Dropout} & \\textbf{SE(3) Agree} & \\textbf{ms/sample} \\\\",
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
        params_k = f"{st['n_trainable_params'] / 1000:.1f}K"
        tex_lines.append(
            f"{LATEX_NAME[m]} & {params_k} & {' & '.join(cells)} & {ag_m * 100:.1f} $\\pm$ {ag_s * 100:.1f} & {lat_m:.2f} \\\\"
        )
    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    tex_path = v2_dir / "table_synth.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")
    print(f"wrote {md_path} and {tex_path}")


if __name__ == "__main__":
    main()
