#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_dielectric_electronic_parity.py
-------------------------------------
Compare predicted electronic dielectric tensors (atoms.info["dielectric_electronic"])
against DFT reference tensors (atoms.info["REF_dielectric_electronic"]) in an xyz
file produced by predict_dielectric_becs.py, and generate a diag / off-diag
parity plot with RMSE / MAE / R^2 metrics.

Usage:
    python plot_dielectric_electronic_parity.py MP-Dielectrics-filtered-predicted.xyz \
        --output-prefix parity_dielectric_electronic
"""

from __future__ import annotations
import argparse
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from ase.io import iread

TENSOR_COMPONENT_LABELS = ["xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Parity plot of predicted vs reference electronic dielectric tensors."
    )
    p.add_argument("input", help="xyz file with dielectric_electronic and REF_dielectric_electronic")
    p.add_argument("--pred-key", default="dielectric_electronic")
    p.add_argument("--ref-key", default="REF_dielectric_electronic")
    p.add_argument("--output-prefix", default="parity_dielectric_electronic")
    return p.parse_args()


def write_per_structure_csv(path: str, material_ids, formulas, ref_tensors, pred_tensors):
    """One row per structure with all 9 ref/pred tensor components (wide format)."""
    fieldnames = ["frame_index", "material_id", "formula"]
    fieldnames += [f"ref_eps_inf_{c}" for c in TENSOR_COMPONENT_LABELS]
    fieldnames += [f"pred_eps_inf_{c}" for c in TENSOR_COMPONENT_LABELS]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (mid, formula, ref, pred) in enumerate(
            zip(material_ids, formulas, ref_tensors, pred_tensors)
        ):
            row = {"frame_index": idx, "material_id": mid, "formula": formula}
            for c, label in zip(ref.reshape(9), TENSOR_COMPONENT_LABELS):
                row[f"ref_eps_inf_{label}"] = float(c)
            for c, label in zip(pred.reshape(9), TENSOR_COMPONENT_LABELS):
                row[f"pred_eps_inf_{label}"] = float(c)
            writer.writerow(row)


def metrics(x: np.ndarray, y: np.ndarray) -> dict:
    resid = y - x
    rmse = float(np.sqrt(np.mean(resid**2)))
    mae = float(np.mean(np.abs(resid)))
    if x.size >= 2 and float(np.ptp(x)) > 0.0:
        slope, intercept = np.polyfit(x, y, 1)
        yhat = slope * x + intercept
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    else:
        slope, intercept, r2 = float("nan"), float("nan"), float("nan")
    return {"n": int(x.size), "rmse": rmse, "mae": mae, "r2": r2,
            "slope": float(slope), "intercept": float(intercept)}


def main():
    args = parse_args()

    ref_rows = []
    pred_rows = []
    material_ids = []
    formulas = []
    n_skipped = 0
    for atoms in iread(args.input, index=":"):
        if args.pred_key not in atoms.info or args.ref_key not in atoms.info:
            n_skipped += 1
            continue
        ref_rows.append(np.asarray(atoms.info[args.ref_key], dtype=float).reshape(3, 3))
        pred_rows.append(np.asarray(atoms.info[args.pred_key], dtype=float).reshape(3, 3))
        material_ids.append(atoms.info.get("material_id", ""))
        formulas.append(atoms.get_chemical_formula())

    if not ref_rows:
        raise SystemExit(f"No frames with both '{args.ref_key}' and '{args.pred_key}' found in {args.input}")

    REF = np.stack(ref_rows, axis=0)   # (n_frames, 3, 3)
    PRED = np.stack(pred_rows, axis=0)
    print(f"Loaded {len(REF)} frames ({n_skipped} skipped for missing keys).")

    csv_path = f"{args.output_prefix}_ref_vs_pred.csv"
    write_per_structure_csv(csv_path, material_ids, formulas, ref_rows, pred_rows)
    print(f"Wrote {csv_path}")

    diag_ref = np.concatenate([REF[:, i, i] for i in range(3)])
    diag_pred = np.concatenate([PRED[:, i, i] for i in range(3)])
    off_pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    off_ref = np.concatenate([REF[:, i, j] for i, j in off_pairs])
    off_pred = np.concatenate([PRED[:, i, j] for i, j in off_pairs])

    stat_diag = metrics(diag_ref, diag_pred)
    stat_off = metrics(off_ref, off_pred)
    print("Diagonal eps_inf:    ", stat_diag)
    print("Off-diagonal eps_inf:", stat_off)

    fig, axs = plt.subplots(1, 2, figsize=(10.8, 5.2), constrained_layout=True)
    for ax, x, y, stat, title in (
        (axs[0], diag_ref, diag_pred, stat_diag, "Diagonal"),
        (axs[1], off_ref, off_pred, stat_off, "Off-diagonal"),
    ):
        vals = np.r_[x, y]
        lo, hi = np.percentile(vals, [1, 99])
        if title == "Diagonal":
            lim = (0.0, max(hi, 1.0) * 1.05)
        else:
            lim_abs = max(abs(lo), abs(hi), 1e-6)
            lim = (-1.05 * lim_abs, 1.05 * lim_abs)

        ax.scatter(x, y, s=6, alpha=0.25, c="tab:blue", edgecolors="none")
        ax.plot(lim, lim, "--", color="0.3", lw=1.2)
        if np.isfinite(stat["slope"]):
            xx = np.linspace(*lim, 200)
            ax.plot(xx, stat["slope"] * xx + stat["intercept"], color="tab:orange", lw=1.4)
        ax.text(
            0.02, 0.98,
            f"n={stat['n']}\nR²={stat['r2']:.3f}\nRMSE={stat['rmse']:.4g}\nMAE={stat['mae']:.4g}",
            transform=ax.transAxes, ha="left", va="top", fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", boxstyle="round,pad=0.25"),
        )
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{title} eps_inf")
        ax.set_xlabel("Reference (DFT) dielectric_electronic")
        ax.set_ylabel("Predicted dielectric_electronic")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.suptitle("Electronic dielectric tensor parity (MACEField-omat-dielectric, pt_head)")
    out_png = f"{args.output_prefix}.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    summary = {"diagonal": stat_diag, "off_diagonal": stat_off, "n_frames": len(REF), "n_skipped": n_skipped}
    with open(f"{args.output_prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {out_png} and {args.output_prefix}_summary.json")


if __name__ == "__main__":
    main()
