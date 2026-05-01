"""
Inspect dataset.zip from The Way Up before unpacking, since extraction is
reportedly ~5.3 TB and a full unzip would fill any reasonable disk. The
20.9 GB archive likely contains both compressed videos (mp4) we want and
expanded raw frames (per-frame jpgs/pngs) we don't.

Usage:
    python3 scripts/inspect_way_up_zip.py data/way_up/dataset.zip
    python3 scripts/inspect_way_up_zip.py data/way_up/dataset.zip --extract \
        --pattern '*.json' --pattern '*.mp4' --pattern '*.csv'
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def summarise(zip_path: Path):
    print(f"opening {zip_path}  ({zip_path.stat().st_size/1e9:.1f} GB on disk)")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if not names:
            print("empty archive?")
            return

        ext_counts: Counter = Counter()
        ext_sizes: Counter = Counter()
        per_ext_examples: defaultdict = defaultdict(list)
        total_size = 0
        for info in zf.infolist():
            ext = Path(info.filename).suffix.lower() or "(no-ext)"
            ext_counts[ext] += 1
            ext_sizes[ext] += info.file_size
            total_size += info.file_size
            if len(per_ext_examples[ext]) < 3:
                per_ext_examples[ext].append(info.filename)

        print(f"\n{len(names)} entries, "
              f"{total_size/1e9:.1f} GB uncompressed total\n")
        print(f"  {'extension':10s} {'count':>8s} {'GB uncomp.':>12s}  examples")
        for ext, count in ext_counts.most_common():
            print(f"  {ext:10s} {count:>8d} {ext_sizes[ext]/1e9:>12.2f}  "
                  f"{per_ext_examples[ext][0]}")
            for ex in per_ext_examples[ext][1:]:
                print(f"  {' '*32}        {ex}")

        # Top-level layout
        roots = sorted({n.split('/', 1)[0] for n in names if n})
        print(f"\ntop-level entries ({len(roots)}):")
        for r in roots[:15]:
            print(f"  {r}")
        if len(roots) > 15:
            print(f"  ... +{len(roots) - 15} more")

        # Likely annotation files (small JSON / CSV / TXT / YAML)
        light_kinds = {".json", ".csv", ".txt", ".yaml", ".yml", ".md"}
        light_files = [info for info in zf.infolist()
                       if Path(info.filename).suffix.lower() in light_kinds
                       and info.file_size < 50 * 1024 * 1024]
        if light_files:
            print(f"\nlikely annotation files ({len(light_files)} small text/JSON):")
            for info in light_files[:20]:
                print(f"  {info.file_size/1024:>8.0f} KB  {info.filename}")
            if len(light_files) > 20:
                print(f"  ... +{len(light_files) - 20} more")


def extract_selective(zip_path: Path, dest: Path, patterns: list[str]):
    print(f"extracting matches of {patterns} into {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    extracted = 0
    skipped = 0
    bytes_extracted = 0
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        for info in infos:
            name = info.filename
            if not any(fnmatch.fnmatch(name, p) for p in patterns):
                skipped += 1
                continue
            zf.extract(info, dest)
            extracted += 1
            bytes_extracted += info.file_size
            if extracted % 50 == 0:
                print(f"  ... extracted {extracted} files, "
                      f"{bytes_extracted/1e9:.2f} GB so far")
    print(f"\nextracted {extracted} files ({bytes_extracted/1e9:.2f} GB), "
          f"skipped {skipped}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("zip_path")
    p.add_argument("--extract", action="store_true",
                   help="Also extract matching files")
    p.add_argument("--dest", default=None,
                   help="Extraction destination (default: zip's directory)")
    p.add_argument("--pattern", action="append", default=[],
                   help="Glob to extract (repeatable). Default extracts "
                        "JSON, CSV, MP4 only.")
    args = p.parse_args()

    zp = Path(args.zip_path)
    if not zp.exists():
        print(f"not found: {zp}")
        sys.exit(1)

    summarise(zp)

    if args.extract:
        patterns = args.pattern or ["*.json", "*.csv", "*.mp4", "*.MP4",
                                     "*.txt", "*.md", "*.yaml", "*.yml"]
        dest = Path(args.dest) if args.dest else zp.parent / "extracted"
        extract_selective(zp, dest, patterns)


if __name__ == "__main__":
    main()
