#!/usr/bin/env python3
"""Run several train.py experiments one after another in the background, with pause and resume.

    python scripts/train_queue.py start configs/ablation/*.yaml            # one run per config file
    python scripts/train_queue.py start image_only can_text --suffix _5ep -- --epochs 5 --save-every 225
    python scripts/train_queue.py status
    python scripts/train_queue.py pause     # checkpoint after the current step, stop, free the GPU
    python scripts/train_queue.py start     # continue the saved queue exactly where it stopped

A queue entry is a config file (configs/*.yaml; the run goes to its output_dir) or an experiment
name (the run goes to storage/runs/<experiment><suffix>). Every run uses `--resume auto`, so a
paused or crashed run continues from its newest checkpoint, and a run with finished.json is
skipped. Everything after `--` is passed to train.py unchanged.

Pause: the running train.py gets SIGUSR1, finishes its current optimizer step (a few seconds;
up to about a minute if it is validating), saves a checkpoint and exits with code 75. The queue
then stops without starting the next experiment. Starting again resumes at that exact step.

Files in storage/runs/:
    queue.json              the queue (experiments, suffix, train.py arguments) and running pids
    queue.log               what the queue did, with times and exit codes
    <run folder name>.out   console output of each run (appended on every resume)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "storage" / "runs"
QUEUE = RUNS / "queue.json"
PAUSE_FLAG = RUNS / "queue.pause"
LOG = RUNS / "queue.log"
PAUSED_EXIT = 75  # train.PAUSED_EXIT (not imported: train.py pulls in torch)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load() -> dict:
    if not QUEUE.exists():
        sys.exit(f"no queue yet: python {Path(__file__).name} start EXPERIMENT ... [-- train.py args]")
    return json.loads(QUEUE.read_text())


def store(q: dict) -> None:
    tmp = QUEUE.with_suffix(".tmp")
    tmp.write_text(json.dumps(q, indent=1))
    tmp.replace(QUEUE)


def alive(pid: int | None, needle: str) -> bool:
    """pid is running and its command line contains needle (guards against reused pids)."""
    if not pid:
        return False
    try:
        return needle in Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return False


def is_config(entry: str) -> bool:
    return entry.endswith((".yaml", ".yml"))


def config_output_dir(config: str) -> Path:
    """The run folder a config trains into, as train.py works it out."""
    import yaml

    cfg = {k.replace("-", "_"): v for k, v in (yaml.safe_load((ROOT / config).read_text()) or {}).items()}
    if "experiment" not in cfg:
        raise ValueError(f"{config}: no `experiment:`")
    return ROOT / (cfg.get("output_dir") or f"storage/runs/{cfg['experiment']}")


def label(entry: str) -> str:
    return Path(entry).stem if is_config(entry) else entry


def train_command(q: dict, entry: str) -> list[str]:
    if is_config(entry):
        return [sys.executable, "train.py", "--config", entry, "--resume", "auto", *q["train_args"]]
    return [sys.executable, "train.py", "--experiment", entry, "--output-dir",
            str(run_dir(q, entry).relative_to(ROOT)), "--resume", "auto", *q["train_args"]]


def running_needle(entry: str) -> str:
    """Text the running train.py's command line contains for this entry."""
    return f"--config {entry} " if is_config(entry) else f"--experiment {entry} "


def run_dir(q: dict, exp: str) -> Path:
    if is_config(exp):
        return config_output_dir(exp)
    return RUNS / f"{exp}{q['suffix']}"


def progress(q: dict, exp: str) -> str:
    out = run_dir(q, exp)
    if (out / "finished.json").exists():
        return "finished"
    if not (out / "log.jsonl").exists():
        return "starting (no steps yet)" if (out / "config.json").exists() or out.exists() else "not started"
    step, total = 0, None
    for line in (out / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        step = r.get("step", step)
    if (out / "config.json").exists():
        cfg = json.loads((out / "config.json").read_text())
        a = cfg["args"]
        total = a.get("max_steps") or max(1, int(a["epochs"] * cfg["steps_per_epoch"]))
    ckpts = sorted(p.name for p in out.glob("step_*[0-9]"))
    return (f"step {step}" + (f" of {total} ({step / total:.0%})" if total else "")
            + (f", newest checkpoint {ckpts[-1]}" if ckpts else ", no checkpoint yet"))


# ---------------------------------------------------------------------------- commands
def cmd_start(args) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    if QUEUE.exists():
        old = json.loads(QUEUE.read_text())
        if alive(old.get("runner_pid"), "train_queue.py"):
            sys.exit(f"the queue is already running (pid {old['runner_pid']}); see: status")
    if args.experiments:
        entries = []
        for e in args.experiments:
            if is_config(e):
                path = Path(e).resolve()
                if not path.exists():
                    sys.exit(f"no such config: {e}")
                e = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                if args.suffix:
                    sys.exit("--suffix applies to experiment names, not config files (set output_dir in the config)")
                config_output_dir(e)  # fails early on a config without `experiment:`
            entries.append(e)
        q = {"experiments": entries, "suffix": args.suffix, "train_args": args.train_args}
        store(q)
    else:
        q = load()
        if args.train_args or args.suffix:
            sys.exit("to continue the saved queue, give no experiments, --suffix or train.py arguments")
    PAUSE_FLAG.unlink(missing_ok=True)
    with open(LOG, "a") as log:
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run"], cwd=ROOT,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"queue started (pid {p.pid}): {', '.join(map(label, q['experiments']))}")
    print(f"  extra train.py args: {' '.join(q['train_args']) or '(none)'}")
    print(f"  log: {LOG.relative_to(ROOT)}; per-run output: storage/runs/<run folder>.out")


def cmd_run(args) -> None:
    """The background loop started by `start`."""
    q = load()
    q["runner_pid"], q["child_pid"] = os.getpid(), None
    store(q)
    print(f"{now()} queue: {', '.join(map(label, q['experiments']))}", flush=True)
    try:
        for entry in q["experiments"]:
            exp, out = label(entry), run_dir(q, entry)
            if (out / "finished.json").exists():
                print(f"{now()} {exp}: already finished, skipped", flush=True)
                continue
            if PAUSE_FLAG.exists():
                break
            cmd = train_command(q, entry)
            print(f"{now()} {exp}: start  {' '.join(cmd[1:])}", flush=True)
            with open(RUNS / f"{out.name}.out", "a") as f:
                child = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
                q["child_pid"] = child.pid
                store(q)
                rc = child.wait()
            q["child_pid"] = None
            store(q)
            if rc == PAUSED_EXIT:
                print(f"{now()} {exp}: paused ({progress(q, entry)})", flush=True)
                break
            if rc == 0 and (out / "finished.json").exists():
                print(f"{now()} {exp}: finished", flush=True)
            else:
                print(f"{now()} {exp}: FAILED with exit code {rc}; see {out.name}.out. Going on with the next one", flush=True)
        else:
            print(f"{now()} queue done", flush=True)
            return
        print(f"{now()} queue paused; continue with: python scripts/train_queue.py start", flush=True)
    finally:
        q["runner_pid"] = q["child_pid"] = None
        store(q)
        PAUSE_FLAG.unlink(missing_ok=True)


def cmd_pause(args) -> None:
    q = load()
    if not alive(q.get("runner_pid"), "train_queue.py"):
        print("the queue is not running; nothing to pause")
        return
    PAUSE_FLAG.touch()
    child = q.get("child_pid")
    if alive(child, "train.py"):
        os.kill(child, signal.SIGUSR1)
        print(f"asked train.py (pid {child}) to save a checkpoint after its current step and stop ...", flush=True)
    t0 = time.time()
    while alive(q.get("runner_pid"), "train_queue.py") and time.time() - t0 < args.wait:
        time.sleep(2)
    if alive(q.get("runner_pid"), "train_queue.py"):
        print(f"still saving after {args.wait} s (it may be in validation); run status again in a minute")
        return
    print(f"paused in {time.time() - t0:.0f} s; the GPU is free. Continue with: python scripts/train_queue.py start")
    for entry in q["experiments"]:
        print(f"  {label(entry):18s} {progress(q, entry)}")


def cmd_status(args) -> None:
    q = load()
    running = alive(q.get("runner_pid"), "train_queue.py")
    print(f"queue {'RUNNING' if running else 'not running'}; suffix {q['suffix']!r}; "
          f"extra train.py args: {' '.join(q['train_args']) or '(none)'}")
    for entry in q["experiments"]:
        now_running = running and alive(q.get("child_pid"), running_needle(entry))
        print(f"  {label(entry):18s} {progress(q, entry)}{'   <- training now' if now_running else ''}")


def main() -> None:
    argv = sys.argv[1:]
    train_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, train_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="start a new queue, or continue the saved one when no entries are given")
    s.add_argument("experiments", nargs="*", metavar="config.yaml|experiment")
    s.add_argument("--suffix", default=None, help="run folder = storage/runs/<experiment><suffix> (new queue only)")
    p = sub.add_parser("pause", help="checkpoint after the current step and stop")
    p.add_argument("--wait", type=int, default=300, help="seconds to wait for the checkpoint")
    sub.add_parser("status")
    sub.add_parser("run", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.train_args = train_args
    if args.cmd == "start" and args.experiments and args.suffix is None:
        args.suffix = ""
    {"start": cmd_start, "run": cmd_run, "pause": cmd_pause, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
