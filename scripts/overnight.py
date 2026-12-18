"""Run experiments on a Mac unattended or while travelling, without hurting the Mac.

    python scripts/overnight.py synthetic-600 rl

Needs no internet. Pauses on battery below --battery percent, and goes on when the charger is back.
Stops if memory pressure turns critical, swap grows by more than 6 GB, or the time is up. Run the same
command again to continue: training saves its state every 10 steps.
A closed lid puts the Mac to sleep, which only pauses the run. Do not force it awake inside a bag.
W&B is off here. Send the charts later with: python scripts/train.py upload --run NAME
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--hours", type=float, default=9, help="hours of work, not counting pauses and sleep")
ap.add_argument("--swap", type=float, default=6, help="GB of extra swap allowed")
ap.add_argument("--battery", type=int, default=50, help="pause below this percentage when not charging; 101: always")
ap.add_argument("--every", type=float, default=15, help="seconds between checks")
args = ap.parse_args()

read = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True).stdout
swap_gb = lambda: float(re.search(r"used = ([\d.]+)M", read("sysctl", "-n", "vm.swapusage"))[1]) / 1024
critical = lambda: read("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip() == "4"
plugged_in = lambda: "AC Power" in read("pmset", "-g", "batt")
battery = lambda: int(re.search(r"(\d+)%", read("pmset", "-g", "batt"))[1])
low = lambda: not plugged_in() and battery() < args.battery

(ROOT / "runs").mkdir(exist_ok=True)
log = ROOT / "runs" / "overnight.log"
# The GPU may use what macOS recommends (about 19 GB of 24) and no more: past that, training stops with an error.
env = {**os.environ, "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.8",
       "HF_HUB_OFFLINE": "1", "WANDB_MODE": "disabled"}  # the model is on disk: a lost connection cannot matter
worked, swap_at_start, bad, paused, awake = 0.0, swap_gb(), 0, False, None
with open(log, "a") as out:
    job = subprocess.Popen(
        ["nice", sys.executable, "-W", "ignore", "-u", "scripts/experiment.py", "run", *args.names],
        cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"running {', '.join(args.names)}; follow it with: tail -f {log}", flush=True)

    def keep_awake(on: bool) -> None:
        global awake
        if awake:
            awake.terminate()
            awake.wait()
        awake = subprocess.Popen(["caffeinate", "-ims"]) if on else None

    def stop(why: str) -> None:
        print(f"stopped after {worked / 3600:.1f} h of work: {why}", flush=True)
        keep_awake(False)
        if paused and job.poll() is None:
            os.killpg(job.pid, signal.SIGCONT)  # a paused process cannot react to being stopped
        for how in (signal.SIGTERM, signal.SIGKILL):  # ask first, then insist
            try:
                os.killpg(job.pid, how)  # the whole group, training included
                time.sleep(5)
            except (ProcessLookupError, PermissionError):
                break  # already gone
        job.poll()
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, lambda *_: stop("asked to"))
    try:
        keep_awake(True)
        while job.poll() is None:
            tick = time.monotonic()  # on a Mac this clock stands still during sleep
            time.sleep(args.every)
            if paused != low() and job.poll() is None:
                paused = not paused
                os.killpg(job.pid, signal.SIGSTOP if paused else signal.SIGCONT)
                keep_awake(not paused)
                print(time.strftime("%H:%M ") + (f"paused: battery at {battery()}%" if paused else "going on"), flush=True)
            if paused:
                continue
            worked += time.monotonic() - tick
            bad = bad + 1 if critical() else 0
            if bad >= 2:
                stop("memory pressure is critical")
            if swap_gb() - swap_at_start > args.swap:
                stop(f"swap grew by more than {args.swap:g} GB")
            if worked > args.hours * 3600:
                stop("time is up")
    except KeyboardInterrupt:
        stop("asked to")
keep_awake(False)
print(f"ended after {worked / 3600:.1f} h of work with code {job.returncode}")
raise SystemExit(job.returncode)
