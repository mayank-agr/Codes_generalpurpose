#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_dielectric_becs.py
---------------------------
Given an xyz/extxyz file and a MACEField model, predict the electronic
dielectric tensor (eps_inf = I + chi) and Born effective charges (BECs)
for every structure in the file.

Usage:
    python predict_dielectric_becs.py input.xyz model.model \
        --output output.xyz --head Default --device cpu
"""

from __future__ import annotations
import argparse
import os
import numpy as np
from ase.io import iread, write
from mace.calculators import MACECalculator
from mace.tools import torch_tools


def reshape_alpha(alpha_raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(alpha_raw, dtype=float)
    if arr.shape == (3, 3):
        return arr
    return arr.reshape(-1)[-9:].reshape(3, 3)


def reshape_becs(becs_raw: np.ndarray, natoms: int) -> np.ndarray:
    arr = np.asarray(becs_raw, dtype=float)
    if arr.shape == (natoms, 3, 3):
        return arr
    if arr.size == natoms * 9:
        return arr.reshape(natoms, 3, 3)
    raise ValueError(f"Unexpected BECs shape {arr.shape}, expected (N,3,3) or (N,9)")


def parse_args():
    p = argparse.ArgumentParser(
        description="Predict the electronic dielectric tensor and BECs from a MACEField model."
    )
    p.add_argument("input", help="Input xyz/extxyz file (one or more structures)")
    p.add_argument("model", help="Path to a MACEField model (.model/.pt)")
    p.add_argument("--output", default=None,
                   help="Output xyz file; per-structure results are stored in "
                        "atoms.info['dielectric_electronic'] and atoms.arrays['BECs']. "
                        "If omitted, results are only printed to stdout.")
    p.add_argument("--head", default="Default", help="Model head to use")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--electric-field", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                   metavar=("Ex", "Ey", "Ez"),
                   help="Macroscopic electric field (V/Ang) at which to evaluate the model")
    p.add_argument("--progress-every", type=int, default=200,
                   help="Print a progress line every N frames (0 to disable)")
    p.add_argument("--verbose", action="store_true",
                   help="Print the full predicted tensors for every frame")
    p.add_argument("--append-output", action="store_true",
                   help="Append to OUTPUT if it exists; otherwise overwrite")
    p.add_argument("--start", type=int, default=0,
                   help="Skip the first N frames from INPUT (useful when resuming)")
    return p.parse_args()


def compute_dielectric_becs(atoms, calc):
    atoms.calc = calc
    _ = atoms.get_potential_energy()
    chi = reshape_alpha(calc.results["polarizability"])
    becs = reshape_becs(calc.results["becs"], len(atoms))
    return chi, becs


def annotate_atoms(atoms, chi, becs):
    eps_inf = np.eye(3) + chi
    eps_inf = 0.5 * (eps_inf + eps_inf.T)

    atoms.info["dielectric_electronic"] = eps_inf.reshape(9)
    atoms.arrays["BECs"] = becs.reshape(len(atoms), 9)

    # If DFT reference polarizability is available (e.g. MP-Dielectrics xyz
    # files), also stash the equivalent reference electronic dielectric
    # tensor for later benchmarking, using the same eps_inf = I + chi_ref
    # relation as the prediction above.
    if "REF_polarizability" in atoms.info:
        chi_ref = reshape_alpha(atoms.info["REF_polarizability"])
        eps_inf_ref = np.eye(3) + chi_ref
        eps_inf_ref = 0.5 * (eps_inf_ref + eps_inf_ref.T)
        atoms.info["REF_dielectric_electronic"] = eps_inf_ref.reshape(9)

    return eps_inf


def main():
    args = parse_args()
    torch_tools.set_default_dtype(args.dtype)

    import torch

    calc = MACECalculator(
        model_paths=args.model,
        model_type="MACEField",
        device=args.device,
        default_dtype=args.dtype,
        head=args.head,
        electric_field=torch.tensor(args.electric_field, dtype=torch.get_default_dtype()),
    )
    # Lazily-built CPU fallback calculator, only constructed if a CUDA OOM
    # is hit (large structures on a shared/small GPU can exceed memory
    # during the polarizability/BEC backward pass).
    cpu_calc = None

    if args.output and os.path.exists(args.output) and not args.append_output:
        os.remove(args.output)

    processed = 0
    failures = 0
    total_in = 0
    for idx, atoms in enumerate(iread(args.input, index=":")):
        if idx < args.start:
            continue
        total_in += 1

        try:
            chi, becs = compute_dielectric_becs(atoms, calc)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cpu_calc is None:
                print(f"[frame {idx}] CUDA OOM; building a CPU fallback calculator...")
                cpu_calc = MACECalculator(
                    model_paths=args.model,
                    model_type="MACEField",
                    device="cpu",
                    default_dtype=args.dtype,
                    head=args.head,
                    electric_field=torch.tensor(args.electric_field, dtype=torch.get_default_dtype()),
                )
            try:
                chi, becs = compute_dielectric_becs(atoms, cpu_calc)
            except Exception as e2:
                atoms.info["dielectric_error"] = f"{type(e2).__name__}: {e2}"
                if args.output:
                    write(args.output, atoms, append=True)
                failures += 1
                continue
        except Exception as e:
            atoms.info["dielectric_error"] = f"{type(e).__name__}: {e}"
            if args.output:
                write(args.output, atoms, append=True)
            failures += 1
            continue

        eps_inf = annotate_atoms(atoms, chi, becs)
        processed += 1

        if args.verbose:
            print(f"[frame {idx}] {atoms.get_chemical_formula()}")
            print(f"  dielectric_electronic (eps_inf):\n{eps_inf}")
        elif args.progress_every and (idx + 1) % args.progress_every == 0:
            print(f"...processed {idx + 1} frames ({failures} failures)")

        if args.output:
            write(args.output, atoms, append=True)

    print(
        f"Done. Input frames visited: {total_in}, "
        f"Success: {processed}, Failures: {failures}."
    )
    if args.output:
        print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
