#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fetch_matbench_structures.py
------------------------------
Download the official Matbench dielectric benchmark payload (the same
source used by ../Dielectrics/check-matbench-dielectric-overlap.py) and
export the exact structures referenced by a set of matbench_index values
to an xyz file, so predict_dielectric_becs.py can be run on the *same*
atomic geometries the paper's own benchmark CSV was computed from.

This removes the "approximate StructureMatcher match" ambiguity between
MP-Dielectrics-filtered.extxyz and the Matbench structures: here we pull
the Matbench structures directly, by index, with no re-matching involved.

Usage:
    python fetch_matbench_structures.py \
        --matbench-indices-from parity_vs_paper_csv.csv \
        --output matbench_structures.xyz \
        --cache matbench_dielectric.json.gz
"""

from __future__ import annotations
import argparse
import csv
import gzip
import json
from pathlib import Path

import requests
from ase.io import write
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

MATBENCH_DIELECTRIC_URL = "https://ml.materialsproject.org/projects/matbench_dielectric.json.gz"
DEFAULT_USER_AGENT = "Mozilla/5.0 (mace-field tests_mayank benchmark)"


def parse_args():
    p = argparse.ArgumentParser(
        description="Fetch exact Matbench-dielectric structures by index and export to xyz."
    )
    p.add_argument("--matbench-indices-from", required=True,
                   help="CSV with a 'matbench_index' column (e.g. parity_vs_paper_csv.csv)")
    p.add_argument("--output", default="matbench_structures.xyz")
    p.add_argument("--cache", default="matbench_dielectric.json.gz",
                   help="Local cache path for the downloaded payload")
    p.add_argument("--refresh", action="store_true", help="Re-download even if cache exists")
    p.add_argument("--timeout", type=float, default=60.0)
    return p.parse_args()


def download_payload(cache_path: Path, refresh: bool, timeout: float) -> bytes:
    if cache_path.exists() and not refresh:
        print(f"Using cached payload: {cache_path}")
        return cache_path.read_bytes()
    print(f"Downloading {MATBENCH_DIELECTRIC_URL} ...")
    response = requests.get(
        MATBENCH_DIELECTRIC_URL, headers={"User-Agent": DEFAULT_USER_AGENT}, timeout=timeout
    )
    response.raise_for_status()
    cache_path.write_bytes(response.content)
    print(f"Cached payload to {cache_path} ({len(response.content)} bytes)")
    return response.content


def main():
    args = parse_args()

    with open(args.matbench_indices_from, newline="") as f:
        rows = list(csv.DictReader(f))
    wanted = sorted({int(r["matbench_index"]) for r in rows})
    print(f"Requesting {len(wanted)} unique matbench_index values from {args.matbench_indices_from}")

    payload = download_payload(Path(args.cache), args.refresh, args.timeout)
    raw = json.loads(gzip.decompress(payload).decode("utf-8"))
    if not isinstance(raw, dict) or set(raw.keys()) != {"index", "columns", "data"}:
        raise SystemExit("Unexpected Matbench dielectric payload format.")
    if raw["columns"] != ["structure", "n"]:
        raise SystemExit(f"Unexpected Matbench dielectric columns: {raw['columns']}")

    by_index = {int(idx): row for idx, row in zip(raw["index"], raw["data"])}

    adaptor = AseAtomsAdaptor()
    out_atoms = []
    missing = []
    for mb_idx in wanted:
        if mb_idx not in by_index:
            missing.append(mb_idx)
            continue
        structure_dict, n_ref = by_index[mb_idx]
        structure = Structure.from_dict(structure_dict)
        atoms = adaptor.get_atoms(structure)
        atoms.info["matbench_index"] = mb_idx
        atoms.info["matbench_n"] = float(n_ref)
        out_atoms.append(atoms)

    if missing:
        print(f"Warning: {len(missing)} matbench_index values not found in payload: {missing[:10]}...")

    write(args.output, out_atoms)
    print(f"Wrote {len(out_atoms)} structures to {args.output}")


if __name__ == "__main__":
    main()
