#!/usr/bin/env python3
"""Download and lay out the DriveLM-nuScenes data that speedtrap-vlm trains on.

Result (under --root, default storage/drivelm):

    QA_dataset_nus/v1_1_train_nus.json        DriveLM QA, train (with answers)
    QA_dataset_nus/v1_1_val_nus_q_only.json   DriveLM QA, val (questions only)
    nuscenes/samples/CAM_*/*.jpg              DriveLM's nuScenes image subset (train + val)
    nuscenes/v1.0-trainval/*.json             nuScenes metadata tables   (manual download)
    nuscenes/maps/*.png                       nuScenes map rasters       (manual download)
    nuscenes/can_bus/scene-*_*.json           nuScenes CAN bus expansion (manual download)
    downloads/, nuscenes/downloads/           the original archives

Every step is skipped when its output is already there, so the script can be re-run at any
time; it ends by checking image counts and that every QA image path exists on disk.

DriveLM is a gated Hugging Face dataset: accept its terms at
https://huggingface.co/datasets/OpenDriveLab/DriveLM and log in with `hf auth login` first.
nuScenes needs a free account at https://www.nuscenes.org, so its two archives are
downloaded by hand; the script prints where to put them and unpacks them when present.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

REPO = "OpenDriveLab/DriveLM"
# Pinned dataset revisions, so everyone gets the same files.
REVISION = "ae973fbd4e8d4684af4ab234d504bd6c5e946868"  # main as of 2025-03-04; v1_1 files unchanged since 2024-04
V1_0_REVISION = "cf0ccd0a1326a1f34ad92ea709976e50fb12542b"  # last revision that still has v1_0_train_nus.json
QA_FILES = ["v1_1_train_nus.json", "v1_1_val_nus_q_only.json"]
IMAGE_ZIPS = ["drivelm_nus_imgs_train.zip", "drivelm_nus_imgs_val.zip"]
CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
EXPECTED_IMAGES_PER_CAMERA = 4871  # 4,072 train + 799 val keyframes
NUSC_ARCHIVES = {
    "can_bus.zip": "CAN bus expansion (nuScenes download page > Expansions > CAN bus expansion)",
    "v1.0-trainval_meta.tgz": "Full dataset (v1.0) > Trainval > Metadata (any region mirror)",
}
STATE_FILE = ".prepare_state.json"


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ state (which steps are done)
def load_state(root: Path) -> dict:
    p = root / STATE_FILE
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(root: Path, state: dict) -> None:
    (root / STATE_FILE).write_text(json.dumps(state, indent=2))


# ------------------------------------------------------------------ safe extraction
def _safe_target(base: Path, member: str) -> Path | None:
    """Where an archive member goes under base, or None if it would escape base."""
    p = PurePosixPath(member)
    if p.is_absolute() or ".." in p.parts:
        return None
    return base.joinpath(*p.parts)


def extract_zip(zpath: Path, dest: Path, remap=None) -> tuple[int, int]:
    """Extract zpath into dest, skipping files that already exist with the same size.

    remap(name) -> new relative name or None (skip). Returns (written, skipped).
    """
    written = skipped = 0
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = remap(info.filename) if remap else info.filename
            if name is None:
                continue
            target = _safe_target(dest, name)
            if target is None:
                raise SystemExit(f"refusing unsafe path in {zpath.name}: {info.filename}")
            if target.exists() and target.stat().st_size == info.file_size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            written += 1
    return written, skipped


def extract_tgz(tpath: Path, dest: Path) -> tuple[int, int]:
    written = skipped = 0
    with tarfile.open(tpath, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            target = _safe_target(dest, m.name)
            if target is None:
                raise SystemExit(f"refusing unsafe path in {tpath.name}: {m.name}")
            if target.exists() and target.stat().st_size == m.size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            written += 1
    return written, skipped


# ------------------------------------------------------------------ steps
def check_hf_login() -> None:
    try:
        from huggingface_hub import whoami
    except ImportError:
        raise SystemExit("huggingface_hub is not installed: pip install -r requirements-data.txt") from None
    try:
        user = whoami()["name"]
    except Exception:
        raise SystemExit(
            "Not logged in to Hugging Face.\n"
            "  1. Accept the dataset terms at https://huggingface.co/datasets/OpenDriveLab/DriveLM\n"
            "  2. Run: hf auth login   (or set HF_TOKEN)\n"
            "Then run this script again."
        ) from None
    log(f"[hf] logged in as {user}")


def download_drivelm(root: Path, with_v1_0: bool) -> None:
    from huggingface_hub import hf_hub_download

    qa_dir, dl_dir = root / "QA_dataset_nus", root / "downloads"
    wanted = [(f, qa_dir, REVISION) for f in QA_FILES] + [(f, dl_dir, REVISION) for f in IMAGE_ZIPS]
    if with_v1_0:
        wanted.append(("v1_0_train_nus.json", qa_dir, V1_0_REVISION))
    for fname, d, rev in wanted:
        d.mkdir(parents=True, exist_ok=True)
        log(f"[download] {fname} @ {rev[:8]} -> {d}")
        try:
            hf_hub_download(REPO, fname, repo_type="dataset", revision=rev, local_dir=d)
        except Exception as e:  # gated repo without accepted terms ends up here
            raise SystemExit(
                f"Download of {fname} failed: {e}\n"
                "If this is a 401/403, accept the terms at https://huggingface.co/datasets/OpenDriveLab/DriveLM"
            ) from e


def extract_images(root: Path, state: dict) -> None:
    dl_dir = root / "downloads"
    # train zip holds nuscenes/samples/CAM_*/x.jpg; val zip holds val_data/CAM_*/x.jpg
    remaps = {
        "drivelm_nus_imgs_train.zip": None,
        "drivelm_nus_imgs_val.zip": lambda n: ("nuscenes/samples/" + n[len("val_data/"):]) if n.startswith("val_data/") else None,
    }
    for zname, remap in remaps.items():
        if state.get(f"extracted:{zname}"):
            log(f"[images] {zname} already extracted")
            continue
        zpath = dl_dir / zname
        if not zpath.exists():
            raise SystemExit(f"missing {zpath}; run without --skip-download")
        log(f"[images] extracting {zname} (about 29k files in total; slow on USB or WSL drives)")
        w, s = extract_zip(zpath, root, remap)
        log(f"[images] {zname}: {w} written, {s} already present")
        state[f"extracted:{zname}"] = True
        save_state(root, state)


def nuscenes_step(root: Path, state: dict, nusc_src: Path | None) -> bool:
    """Unpack the nuScenes archives if present. Returns True when both are in place."""
    ns = root / "nuscenes"
    dl = ns / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in NUSC_ARCHIVES:
        target = dl / name
        if not target.exists() and nusc_src and (nusc_src / name).exists():
            log(f"[nuscenes] copying {nusc_src / name} -> {target}")
            shutil.copy2(nusc_src / name, target)
        if not target.exists():
            ok = False
            continue
        if state.get(f"extracted:{name}"):
            log(f"[nuscenes] {name} already extracted")
            continue
        log(f"[nuscenes] extracting {name}")
        if name.endswith(".zip"):
            w, s = extract_zip(target, ns)
        else:
            w, s = extract_tgz(target, ns)
        log(f"[nuscenes] {name}: {w} written, {s} already present")
        state[f"extracted:{name}"] = True
        save_state(root, state)
    if not ok:
        log(
            "\n[nuscenes] Manual step needed. nuScenes requires a (free) account, so download these yourself:\n"
            "  1. Sign in at https://www.nuscenes.org/nuscenes#download and accept the terms of use.\n"
            + "".join(f"  - {n}: {w}\n" for n, w in NUSC_ARCHIVES.items())
            + f"  2. Put both files in {dl}\n"
            "     (or pass --nuscenes-archives <folder that holds them>), then run this script again.\n"
        )
    return ok


def verify(root: Path) -> bool:
    ok = True
    samples = root / "nuscenes" / "samples"
    total = 0
    for cam in CAMERAS:
        n = sum(1 for _ in (samples / cam).glob("*.jpg")) if (samples / cam).exists() else 0
        total += n
        flag = "ok" if n == EXPECTED_IMAGES_PER_CAMERA else f"expected {EXPECTED_IMAGES_PER_CAMERA}"
        ok &= n == EXPECTED_IMAGES_PER_CAMERA
        log(f"[verify] {cam:16s} {n:6d} images  {flag}")
    log(f"[verify] total images: {total}")
    missing = 0
    for f in QA_FILES:
        p = root / "QA_dataset_nus" / f
        if not p.exists():
            log(f"[verify] missing {p}")
            ok = False
            continue
        d = json.loads(p.read_text())
        paths = {ip for sc in d.values() for kf in sc["key_frames"].values() for ip in kf["image_paths"].values()}
        miss = [ip for ip in paths if not (root / "QA_dataset_nus" / ip).resolve().exists()]
        missing += len(miss)
        log(f"[verify] {f}: {len(d)} scenes, {len(paths)} image paths, {len(miss)} missing on disk")
    ok &= missing == 0
    meta = root / "nuscenes" / "v1.0-trainval"
    for t in ["sample", "scene", "log"]:
        if not (meta / f"{t}.json").exists():
            log(f"[verify] nuScenes table {t}.json not found (manual nuScenes step pending)")
            ok = False
    can = root / "nuscenes" / "can_bus"
    n_can = sum(1 for _ in can.glob("scene-*_pose.json")) if can.exists() else 0
    log(f"[verify] CAN bus pose files: {n_can}" + ("" if n_can else " (manual nuScenes step pending)"))
    ok &= n_can > 0
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("DRIVELM_ROOT", "storage/drivelm")),
                    help="dataset folder (default: $DRIVELM_ROOT or storage/drivelm; may be a symlink to another drive)")
    ap.add_argument("--nuscenes-archives", type=Path, default=None,
                    help="folder holding can_bus.zip and v1.0-trainval_meta.tgz, copied into <root>/nuscenes/downloads")
    ap.add_argument("--with-v1-0", action="store_true", help="also fetch the original v1_0_train_nus.json")
    ap.add_argument("--skip-download", action="store_true", help="do not contact Hugging Face; use the archives on disk")
    ap.add_argument("--verify-only", action="store_true", help="only run the final checks")
    args = ap.parse_args()

    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    log(f"[root] {root}")
    state = load_state(root)

    if not args.verify_only:
        if not args.skip_download:
            check_hf_login()
            download_drivelm(root, args.with_v1_0)
        extract_images(root, state)
        nuscenes_step(root, state, args.nuscenes_archives)

    ok = verify(root)
    log("\nAll data in place." if ok else "\nSome checks failed; see the lines above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
