#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_matbench_exact_vs_paper_csv.py
----------------------------------------
Compare our own dielectric_electronic predictions computed on the EXACT
Matbench structures (fetch_matbench_structures.py + predict_dielectric_becs.py)
against the paper's own precomputed CSV
(../Dielectrics/MP-Dielectrics-filtered-matbench-refractive-index-predictions.csv),
joined by matbench_index (no structure re-matching involved this time).

Usage:
    python compare_matbench_exact_vs_paper_csv.py matbench_structures_predicted.xyz \
        --paper-predictions-csv ../Dielectrics/MP-Dielectrics-filtered-matbench-refractive-index-predictions.csv \
        --output-prefix parity_matbench_exact_vs_paper_csv
"""

from __future__ import annotations
import argparse
import csv

import numpy as np
import matplotlib.pyplot as plt
from ase.io import iread


def parse_args():
    p = argparse.ArgumentParser(
        description="Compare our predictions on exact Matbench structures against the paper's own CSV."
    )
    p.add_argument("predicted_xyz", help="Output of predict_dielectric_becs.py run on matbench_structures.xyz")
    p.add_argument("--paper-predictions-csv", required=True)
    p.add_argument("--output-prefix", default="parity_matbench_exact_vs_paper_csv")
    return p.parse_args()


def metrics(x: np.ndarray, y: np.ndarray) -> dict:
    resid = y - x
    rmse = float(np.sqrt(np.mean(resid**2)))
    mae = float(np.mean(np.abs(resid)))
    max_abs = float(np.max(np.abs(resid)))
    if x.size >= 2 and float(np.ptp(x)) > 0.0:
        slope, intercept = np.polyfit(x, y, 1)
        yhat = slope * x + intercept
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    else:
        slope, intercept, r2 = float("nan"), float("nan"), float("nan")
    return {"n": int(x.size), "rmse": rmse, "mae": mae, "max_abs_diff": max_abs,
            "r2": r2, "slope": float(slope), "intercept": float(intercept)}


def main():
    args = parse_args()

    with open(args.paper_predictions_csv, newline="") as f:
        paper_by_index = {int(r["matbench_index"]): r for r in csv.DictReader(f)}

    joined = []
    n_missing = 0
    for atoms in iread(args.predicted_xyz, index=":"):
        mb_idx = int(atoms.info["matbench_index"])
        if mb_idx not in paper_by_index:
            n_missing += 1
            continue
        paper = paper_by_index[mb_idx]
        eps = np.asarray(atoms.info["dielectric_electronic"], dtype=float).reshape(3, 3)
        joined.append(
            {
                "matbench_index": mb_idx,
                "formula": atoms.get_chemical_formula(),
                "our_pred_eps_inf_xx": float(eps[0, 0]),
                "our_pred_eps_inf_yy": float(eps[1, 1]),
                "our_pred_eps_inf_zz": float(eps[2, 2]),
                "paper_pred_eps_inf_x": float(paper["predicted_eps_inf_x"]),
                "paper_pred_eps_inf_y": float(paper["predicted_eps_inf_y"]),
                "paper_pred_eps_inf_z": float(paper["predicted_eps_inf_z"]),
                "matbench_reference_n": float(paper["reference_n"]),
            }
        )

    print(f"Matched {len(joined)} structures by matbench_index ({n_missing} missing from paper CSV).")

    csv_path = f"{args.output_prefix}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(joined[0].keys()))
        writer.writeheader()
        writer.writerows(joined)
    print(f"Wrote {csv_path}")

    our_diag = np.concatenate([
        [r["our_pred_eps_inf_xx"] for r in joined],
        [r["our_pred_eps_inf_yy"] for r in joined],
        [r["our_pred_eps_inf_zz"] for r in joined],
    ])
    paper_diag = np.concatenate([
        [r["paper_pred_eps_inf_x"] for r in joined],
        [r["paper_pred_eps_inf_y"] for r in joined],
        [r["paper_pred_eps_inf_z"] for r in joined],
    ])
    stat = metrics(paper_diag, our_diag)
    print("Our script (exact Matbench structures) vs paper CSV (diag eps_inf):", stat)

    fig, ax = plt.subplots(figsize=(6.0, 5.6), constrained_layout=True)
    lim = (0.0, max(np.max(our_diag), np.max(paper_diag)) * 1.05)
    ax.scatter(paper_diag, our_diag, s=8, alpha=0.35, c="tab:purple", edgecolors="none")
    ax.plot(lim, lim, "--", color="0.3", lw=1.2)
    ax.text(
        0.02, 0.98,
        f"n={stat['n']}\nR²={stat['r2']:.6f}\nRMSE={stat['rmse']:.4g}\nMAE={stat['mae']:.4g}\n"
        f"max|diff|={stat['max_abs_diff']:.4g}",
        transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", boxstyle="round,pad=0.25"),
    )
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Diagonal eps_inf: our script vs paper CSV\n(identical Matbench structures, no re-matching)")
    ax.set_xlabel("Paper CSV predicted eps_inf (diag)")
    ax.set_ylabel("Our script predicted eps_inf (diag)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    out_png = f"{args.output_prefix}.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
