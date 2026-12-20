#!/usr/bin/env python3
"""Pre-resize the camera images once, so training does not decode 1600x900 JPEGs (often on a slow
external drive) six times for every question. Each keyframe has ~90 questions, so this saves a lot.

    python scripts/cache_images.py --size 384x224            # -> storage/cache/384x224/CAM_*/...jpg
    # then pass image_cache="storage/cache/384x224" to DriveLMDataset

Paths mirror nuscenes/samples, so a missing cached file falls back to the original.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def resize_one(job):
    src, dst, size, quality = job
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with Image.open(src) as im:
        im.convert("RGB").resize(size, Image.BICUBIC).save(dst, quality=quality)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("DRIVELM_ROOT", "storage/drivelm")))
    ap.add_argument("--size", default="384x224", help="WxH, the same image_size the dataset uses")
    ap.add_argument("--out", type=Path, default=None, help="default: storage/cache/<size>")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    size = tuple(int(x) for x in args.size.split("x"))
    src_root = args.root / "nuscenes" / "samples"
    out = args.out or Path("storage/cache") / args.size
    jobs = [(str(p), str(out / p.relative_to(src_root)), size, args.quality) for p in sorted(src_root.glob("CAM_*/*.jpg"))]
    print(f"{len(jobs)} images -> {out}")
    done = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for i, n in enumerate(ex.map(resize_one, jobs, chunksize=64), 1):
            done += n
            if i % 2000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({done} new)", flush=True)


if __name__ == "__main__":
    main()
