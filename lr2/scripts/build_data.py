#!/usr/bin/env python
"""Сборка разбиения и манифеста данных (работа, п. 3.1; Правила, п. 5).

    python scripts/build_data.py [--split-seed 0]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Строит data/split.json и data/manifest.json.")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--split-path", default="data/split.json")
    parser.add_argument("--manifest-path", default="data/manifest.json")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr0 import data as data_mod

    split = data_mod.build_split(args.split_seed)
    digest = data_mod.write_split(split, args.split_path)
    manifest = data_mod.build_manifest(split, args.split_path, source_version=__import__("sklearn").__version__)
    data_mod.write_manifest(manifest, args.manifest_path)
    data_mod.validate_manifest(manifest)

    print(f"split: {args.split_path}")
    print(f"  размеры: {split['sizes']}  всего: {split['n_total']}")
    print(f"  sha256: {digest}")
    print(f"manifest: {args.manifest_path}")
    print(f"  source: scikit-learn {manifest['datasets']['load_digits']['source_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
