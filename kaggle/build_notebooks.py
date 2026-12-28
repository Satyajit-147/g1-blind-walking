"""Generate the Kaggle notebooks in this folder.

The notebooks are built from the cell text below so that shared cells (setup,
the training launcher) stay identical across notebooks. Run after editing:
  uv run python kaggle/build_notebooks.py
"""

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent
MJLAB_COMMIT = "447b0edb93844cc6ea25ff1a0aab8dd8ee173730"


def md(text):
  return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
  return {
    "cell_type": "code",
    "metadata": {},
    "execution_count": None,
    "outputs": [],
    "source": text.strip("\n"),
  }


def notebook(cells):
  return {
    "cells": cells,
    "metadata": {
      "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"},
      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
  }


SETUP = f'''
# Setup: install mjlab at a pinned commit into its own uv venv under /tmp.
# /tmp is used so the install is not saved as notebook output.
import os, re, sys, json, time, shutil, threading, subprocess
from pathlib import Path
from datetime import datetime, timezone

MJLAB_COMMIT = "{MJLAB_COMMIT}"
MJLAB_DIR = Path("/tmp/mjlab")
VENV_BIN = MJLAB_DIR / ".venv" / "bin"
OUT = Path("/kaggle/working")
os.environ["WANDB_MODE"] = "offline"
os.environ["MUJOCO_GL"] = "egl"

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

assert shutil.which("nvidia-smi"), (
    "No GPU in this session. Set Accelerator to 'GPU T4 x2'; the account must be phone-verified "
    "and have GPU quota left (kaggle.com/settings).")
smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True)
assert smi.returncode == 0, "No GPU found. In the right panel set Accelerator to 'GPU T4 x2'."
GPUS = [line.split(", ") for line in smi.stdout.strip().splitlines()]
DRIVER = GPUS[0][2]
driver_major = int(DRIVER.split(".")[0])
assert driver_major >= 525, f"Driver {{DRIVER}} is too old for mjlab (needs 525+)."
TORCH_EXTRA = "cu130" if driver_major >= 580 else "cu126"
for g in GPUS:
    print("GPU", g)
print(f"{{len(GPUS)}} GPU(s), driver {{DRIVER}}, using torch extra '{{TORCH_EXTRA}}'")

if not (VENV_BIN / "train").exists():
    t0 = time.time()
    sh(f"{{sys.executable}} -m pip install -q uv")
    sh(f"git init -q {{MJLAB_DIR}}")
    sh(f"git -C {{MJLAB_DIR}} fetch -q --depth 1 https://github.com/mujocolab/mjlab.git {{MJLAB_COMMIT}}")
    sh(f"git -C {{MJLAB_DIR}} checkout -q FETCH_HEAD")
    sh(f"cd {{MJLAB_DIR}} && {{sys.executable}} -m uv sync --frozen --extra {{TORCH_EXTRA}}")
    print(f"Install took {{time.time() - t0:.0f}} s")

sh(f"{{VENV_BIN}}/python -c \\"import torch, warp, mujoco; "
   f"print('torch', torch.__version__, '| cuda available', torch.cuda.is_available(), "
   f"'| gpus', torch.cuda.device_count()); print('warp', warp.__version__, '| mujoco', mujoco.__version__)\\"")
'''

EGL_CHECK = r'''
# Check that headless (EGL) rendering works. Training videos need it.
egl_test = """
import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos='0 0 2'/><geom type='sphere' size='0.2'/></worldbody></mujoco>")
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 240, 320); r.update_scene(d); img = r.render()
print("EGL render OK, image", img.shape, "mean pixel", round(float(img.mean()), 1))
"""
res = subprocess.run([str(VENV_BIN / "python"), "-c", egl_test], capture_output=True, text=True,
                     env={**os.environ, "MUJOCO_GL": "egl"})
EGL_OK = res.returncode == 0
print(res.stdout if EGL_OK else "EGL rendering FAILED, videos will be off:\n" + res.stderr[-2000:])
'''

DEADLINE_SRC = (HERE / "train_with_deadline.py").read_text()

LAUNCHER = f'''
# Training launcher: writes the deadline wrapper, starts one training process per call,
# and keeps its console output in a log file (minus MuJoCo Warp solver warnings, which are
# counted instead because they can fill gigabytes over a long run).
WRAPPER = Path("/tmp/train_with_deadline.py")
WRAPPER.write_text({DEADLINE_SRC!r})

NOISY = ("iterations limit reached", "To disable the print warning")

class Run:
    def __init__(self, task, name, gpu, num_envs, max_iterations, save_interval, deadline,
                 log_root, video=False, video_every_iters=1000, video_steps=300, seed=42,
                 extra_args=()):
        self.task, self.name, self.gpu, self.num_envs = task, name, gpu, num_envs
        self.log_root = Path(log_root)
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.console = self.log_root / f"{{name}}_console.log"
        self.solver_warnings = 0
        cmd = [str(VENV_BIN / "python"), str(WRAPPER), task,
               "--env.scene.num-envs", str(num_envs),
               "--agent.max-iterations", str(max_iterations),
               "--agent.save-interval", str(save_interval),
               "--agent.logger", "tensorboard",
               "--agent.run-name", name,
               "--agent.seed", str(seed),
               "--log-root", str(self.log_root)]
        if video:
            cmd += ["--video", "True", "--video-interval", str(video_every_iters * 24),
                    "--video-length", str(video_steps)]
        cmd += list(extra_args)
        env = {{**os.environ, "TRAIN_DEADLINE": str(deadline)}}
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self.cmd = cmd
        self.start_time = time.time()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, env=env)
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self):
        with open(self.console, "w") as f:
            f.write("$ " + " ".join(self.cmd) + "\\n")
            for line in self.proc.stdout:
                if any(s in line for s in NOISY):
                    self.solver_warnings += 1
                    continue
                f.write(line)
                f.flush()

    def wait(self, timeout=None):
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"{{self.name}}: no exit after {{timeout}} s, killing it", flush=True)
            self.proc.kill()
            self.proc.wait()
        self.thread.join()
        return self.proc.returncode

    def stats(self):
        """Parse the console log for per-iteration numbers printed by RSL-RL."""
        text = self.console.read_text() if self.console.exists() else ""
        grab = lambda key: [float(x) for x in re.findall(key + r":\\s+([-0-9.eE]+)", text)]
        iters = re.findall(r"Learning iteration (\\d+)/(\\d+)", text)
        return {{
            "iterations_done": int(iters[-1][0]) + 1 if iters else 0,
            "iteration_time_s": grab("Iteration time"),
            "collection_time_s": grab("Collection time"),
            "learning_time_s": grab("Learning time"),
            "steps_per_second": grab("Steps per second"),
            "mean_reward": grab("Mean reward"),
            "mean_episode_length": grab("Mean episode length"),
            "stopped_by_deadline": "[deadline]" in text,
            "solver_warnings": self.solver_warnings,
        }}

    def run_dir(self):
        dirs = sorted(self.log_root.glob(f"*/*_{{self.name}}"))
        return dirs[-1] if dirs else None
'''

GPU_MEM = r'''
# Background sampler for peak GPU memory use (MiB) per GPU.
class GpuMemPeak:
    def __init__(self):
        self.peak, self._stop = {}, threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
    def _loop(self):
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            for line in out.strip().splitlines():
                i, used = (int(x) for x in line.split(", "))
                self.peak[i] = max(self.peak.get(i, 0), used)
            time.sleep(2)
    def stop(self):
        self._stop.set(); self.thread.join()
        return self.peak
'''

# --------------------------------------------------------------------------
# Notebook 00: setup check and speed test
# --------------------------------------------------------------------------

SPEED_TEST = r'''
# Speed test: short training runs in a few configurations. About 10 to 15 minutes.
# The first WARMUP iterations of each run are skipped (GPU kernels compile and
# CUDA graphs are captured at the start), the rest are averaged.
ITERS, WARMUP, TIMEOUT_S = 30, 10, 600
FLAT, ROUGH = "Mjlab-Velocity-Flat-Unitree-G1", "Mjlab-Velocity-Rough-Unitree-G1"
SPEED_DIR = OUT / "speedtest"
configs = [
    ("flat_4096_gpu0", [(FLAT, 0, 4096)]),
    ("flat_2048_gpu0", [(FLAT, 0, 2048)]),
    ("rough_4096_gpu0", [(ROUGH, 0, 4096)]),
]
if len(GPUS) >= 2:
    configs.append(("parallel_flat_gpu0_rough_gpu1", [(FLAT, 0, 4096), (ROUGH, 1, 4096)]))

results = []
for label, jobs in configs:
    print(f"=== {label} ===", flush=True)
    mem = GpuMemPeak()
    t0 = time.time()
    runs = [Run(task, f"{label}_{task.split('-')[2].lower()}", gpu, n, ITERS, 1000,
                deadline=t0 + TIMEOUT_S, log_root=SPEED_DIR / "logs") for task, gpu, n in jobs]
    codes = [r.wait(timeout=TIMEOUT_S + 300) for r in runs]
    peak = mem.stop()
    for (task, gpu, n), r, rc in zip(jobs, runs, codes):
        s = r.stats()
        it = s["iteration_time_s"][WARMUP:]
        row = {"config": label, "task": task, "gpu": gpu, "num_envs": n, "exit_code": rc,
               "iterations_done": s["iterations_done"],
               "wall_time_s": round(time.time() - t0, 1),
               "sec_per_iter": round(sum(it) / len(it), 3) if it else None,
               "collection_s": round(sum(s["collection_time_s"][WARMUP:]) / max(len(it), 1), 3),
               "learning_s": round(sum(s["learning_time_s"][WARMUP:]) / max(len(it), 1), 3),
               "env_steps_per_s": round(n * 24 / (sum(it) / len(it))) if it else None,
               "peak_gpu_mem_mib": peak.get(gpu),
               "solver_warnings": s["solver_warnings"]}
        results.append(row)
        print(json.dumps(row), flush=True)
        if rc != 0:
            print(f"Run failed. Last lines of {r.console}:")
            print("\n".join(r.console.read_text().splitlines()[-40:]))
'''

SPEED_SUMMARY = r'''
# Summary and recommendation for the overnight run.
TRAIN_HOURS = 8.0
print(f"{'config':32s} {'task':34s} {'envs':>5s} {'s/iter':>7s} {'steps/s':>8s} {'mem MiB':>8s} {'iters in %.1f h' % TRAIN_HOURS:>14s}")
for r in results:
    fit = int(TRAIN_HOURS * 3600 / r["sec_per_iter"]) if r["sec_per_iter"] else None
    r["iters_in_train_hours"] = fit
    print(f"{r['config']:32s} {r['task']:34s} {r['num_envs']:5d} {r['sec_per_iter'] or float('nan'):7.2f} "
          f"{r['env_steps_per_s'] or 0:8d} {r['peak_gpu_mem_mib'] or 0:8d} {fit or 0:14d}")

by = {(r["config"], r["task"]): r for r in results}
solo_flat = by.get(("flat_4096_gpu0", FLAT), {}).get("sec_per_iter")
solo_rough = by.get(("rough_4096_gpu0", ROUGH), {}).get("sec_per_iter")
par_flat = by.get(("parallel_flat_gpu0_rough_gpu1", FLAT), {}).get("sec_per_iter")
par_rough = by.get(("parallel_flat_gpu0_rough_gpu1", ROUGH), {}).get("sec_per_iter")
if solo_flat and solo_rough and par_flat and par_rough:
    slow = max(par_flat / solo_flat, par_rough / solo_rough)
    print(f"\nRunning flat and rough together slows each run by {100 * (slow - 1):.0f}%.")
    print("Verdict:", "run both in parallel tonight (01 notebook default)." if slow < 1.5
          else "parallel is too slow, set RUNS in the 01 notebook to the flat run only.")

summary = {"mjlab_commit": MJLAB_COMMIT, "gpus": GPUS, "driver": DRIVER, "torch_extra": TORCH_EXTRA,
           "egl_ok": EGL_OK, "train_hours_assumed": TRAIN_HOURS, "results": results,
           "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
(SPEED_DIR / "speedtest.json").write_text(json.dumps(summary, indent=2))
for p in (SPEED_DIR / "logs").glob("*/*/*.pt"):
    p.unlink()  # checkpoints from a 30-iteration run are useless, keep the download small
zip_path = shutil.make_archive(str(OUT / f"speedtest_{datetime.now():%Y%m%d}"), "zip", SPEED_DIR)
print("\nSaved", zip_path)
'''

nb00 = notebook([
  md("""
# 00: Setup check and speed test (Unitree G1, mjlab)

Run this first, interactively (**Run All**, about 15 to 20 minutes). It:
1. installs mjlab at the pinned commit and checks the GPU, driver, torch and EGL rendering,
2. trains for 30 PPO iterations in a few configurations and measures seconds per iteration,
3. prints how many iterations fit in the overnight time budget and whether two runs can share the session (one per T4),
4. saves `speedtest_YYYYMMDD.zip` (numbers and console logs) to the Output panel.

Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.
"""),
  code(SETUP),
  code(EGL_CHECK),
  code(LAUNCHER),
  code(GPU_MEM),
  code(SPEED_TEST),
  code(SPEED_SUMMARY),
])

# --------------------------------------------------------------------------
# Notebook 01: overnight baseline training
# --------------------------------------------------------------------------

TRAIN_PARAMS = r'''
# Parameters. Edit here only.
RUNS = [
    # One run per GPU. With 'GPU T4 x2' both train at the same time for the same quota.
    # Rough uses 2048 envs: its collision settings (ccd_iterations=500, 70 contacts per env)
    # need about 19 GB of scratch memory at 4096 envs, more than a 15 GB T4 has (speed test, 20 Dec).
    dict(task="Mjlab-Velocity-Flat-Unitree-G1", name="flat_baseline", gpu=0, num_envs=4096),
    dict(task="Mjlab-Velocity-Rough-Unitree-G1", name="rough_baseline", gpu=1, num_envs=2048),
]
MIN_ENVS = 1024          # if a run runs out of GPU memory at startup, it is restarted with half the envs, down to this
MAX_ITERATIONS = 30000   # upper bound (mjlab's default for G1); the time limit usually ends the run first
TRAIN_HOURS = 8.0        # wall-clock limit per run; the session also needs about 20 min for install and zipping
SAVE_INTERVAL = 250      # checkpoint (and ONNX export) every N iterations
VIDEO = True             # turned off automatically if EGL rendering fails
VIDEO_EVERY_ITERS = 5000 # each video slows about 13 iterations to 30-65 s; at every 1000 videos cost 1 to 1.5 h of 8 (21 Dec)
VIDEO_STEPS = 300        # 300 control steps = 6 s at 50 Hz
SEED = 42
'''

TRAIN_RUN = r'''
# Start all runs, then print a short progress report every 15 minutes until they finish.
if len(RUNS) > len(GPUS):
    print(f"Only {len(GPUS)} GPU(s): keeping the first {len(GPUS)} run(s).")
    RUNS = RUNS[:len(GPUS)]
LOG_ROOT = OUT / "logs"
start = time.time()
deadline = start + TRAIN_HOURS * 3600

def launch(r, num_envs):
    return Run(r["task"], r["name"], r["gpu"], num_envs, MAX_ITERATIONS, SAVE_INTERVAL, deadline,
               LOG_ROOT, video=VIDEO and EGL_OK, video_every_iters=VIDEO_EVERY_ITERS,
               video_steps=VIDEO_STEPS, seed=SEED, extra_args=r.get("extra_args", ()))

runs = [launch(r, r["num_envs"]) for r in RUNS]
oom_restarts = {r["name"]: [] for r in RUNS}
print(f"Started {len(runs)} run(s) at {datetime.now():%H:%M} UTC, hard stop at "
      f"{datetime.fromtimestamp(deadline):%H:%M} UTC", flush=True)

def report():
    for r in runs:
        s = r.stats()
        rew = s["mean_reward"][-1] if s["mean_reward"] else float("nan")
        eplen = s["mean_episode_length"][-1] if s["mean_episode_length"] else float("nan")
        it_t = s["iteration_time_s"][-20:]
        print(f"  {r.name:16s} {r.num_envs:5d} envs | iter {s['iterations_done']:6d} | reward {rew:8.2f} | "
              f"ep len {eplen:7.1f} | {(sum(it_t) / len(it_t)) if it_t else float('nan'):.2f} s/iter | "
              f"{'running' if r.proc.poll() is None else 'exit ' + str(r.proc.returncode)}", flush=True)

last_report = start
while any(r.proc.poll() is None for r in runs):
    time.sleep(60)
    for i, r in enumerate(runs):
        out_of_memory = r.proc.poll() not in (None, 0) and "Failed to allocate" in r.console.read_text()
        if out_of_memory and r.num_envs // 2 >= MIN_ENVS:
            r.wait()
            failed_log = r.console.with_name(f"{r.name}_oom_{r.num_envs}envs_console.log")
            r.console.rename(failed_log)
            oom_restarts[r.name].append(r.num_envs)
            print(f"{r.name}: out of GPU memory with {r.num_envs} envs, restarting with {r.num_envs // 2}", flush=True)
            runs[i] = launch(RUNS[i], r.num_envs // 2)
    every = 5 * 60 if time.time() - start < 1800 else 15 * 60
    if time.time() - last_report >= every:
        last_report = time.time()
        print(f"[{(time.time() - start) / 3600:.2f} h]")
        report()
codes = [r.wait() for r in runs]
print("Finished. Exit codes:", codes)
report()
'''

TRAIN_PACK = r'''
# Write run_info.json into each run folder and zip each run for download.
for r, rc in zip(runs, codes):
    s = r.stats()
    run_dir = r.run_dir()
    info = {
        "task": r.task, "run_name": r.name, "gpu": r.gpu, "gpu_name": GPUS[r.gpu][1] if r.gpu < len(GPUS) else None,
        "driver": DRIVER, "torch_extra": TORCH_EXTRA, "mjlab_commit": MJLAB_COMMIT,
        "num_envs": r.num_envs, "oom_restarts_from_envs": oom_restarts[r.name],
        "max_iterations": MAX_ITERATIONS, "train_hours_limit": TRAIN_HOURS,
        "save_interval": SAVE_INTERVAL, "seed": SEED, "video": VIDEO and EGL_OK,
        "iterations_done": s["iterations_done"], "stopped_by_deadline": s["stopped_by_deadline"],
        "exit_code": rc, "wall_time_h": round((time.time() - r.start_time) / 3600, 2),
        "mean_sec_per_iter": round(sum(s["iteration_time_s"]) / len(s["iteration_time_s"]), 3) if s["iteration_time_s"] else None,
        "final_mean_reward": s["mean_reward"][-1] if s["mean_reward"] else None,
        "final_mean_episode_length": s["mean_episode_length"][-1] if s["mean_episode_length"] else None,
        "solver_warnings": s["solver_warnings"],
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(json.dumps(info, indent=2))
    if run_dir is None:
        print(f"No run folder for {r.name}; console log is at {r.console}")
        continue
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    shutil.copy(r.console, run_dir / "console.log")
    for failed_log in LOG_ROOT.glob(f"{r.name}_oom_*_console.log"):
        shutil.copy(failed_log, run_dir / failed_log.name)
    zip_path = shutil.make_archive(str(OUT / f"{r.name}_{datetime.now():%Y%m%d}"), "zip",
                                   root_dir=run_dir.parent, base_dir=run_dir.name)
    print("Saved", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.0f} MB)")

# The raw logs would otherwise be downloaded a second time next to the zips. Delete them only
# if every run has a zip that reads back without errors.
import zipfile
zips = sorted(OUT.glob(f"*_{datetime.now():%Y%m%d}.zip"))
ok = len(zips) >= len(runs) and all(zipfile.ZipFile(z).testzip() is None for z in zips)
if ok:
    shutil.rmtree(LOG_ROOT)
    print("Zips verified; removed raw logs from the output.")
else:
    print("Zips missing or damaged; keeping raw logs in", LOG_ROOT)
'''

# --------------------------------------------------------------------------
# Notebook 02: blind test (stock G1 tasks without true velocity and height map in the actor)
# --------------------------------------------------------------------------

TRAIN_PARAMS_BLIND = r"""
# Parameters. Edit here only.
RUNS = [
    # Same as the 20 Dec baselines except the actor's observations (see humanoid_task/blind_baseline.py).
    dict(task="Humanoid-Blind-Flat-G1", name="flat_blind", gpu=0, num_envs=4096),
    dict(task="Humanoid-Blind-Rough-G1", name="rough_blind", gpu=1, num_envs=2048),
]
MIN_ENVS = 1024
MAX_ITERATIONS = 30000
TRAIN_HOURS = 4.0        # enough to see whether blind walking learns (flat walked by iteration 600, rough began climbing terrain near 3000); 15 GPU-hours left this week (21 Dec)
SAVE_INTERVAL = 250
VIDEO = True
VIDEO_EVERY_ITERS = 5000
VIDEO_STEPS = 300
SEED = 42
"""

TASK_FILES = {
  f"humanoid_task/{f.name}": f.read_text() for f in sorted((HERE.parent / "humanoid_task").glob("*.py"))
}

TASKS = f"""
# Write our task package (humanoid_task/) to /tmp/humanoid. The training wrapper imports it when
# TASKS_PATH is set, which registers our tasks next to mjlab's.
TASK_FILES = {TASK_FILES!r}
for rel, text in TASK_FILES.items():
    path = Path("/tmp/humanoid") / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
os.environ["TASKS_PATH"] = "/tmp/humanoid"
res = subprocess.run([str(VENV_BIN / "python"), "-c",
                      "import sys; sys.path.insert(0, '/tmp/humanoid'); import humanoid_task; "
                      "from mjlab.tasks.registry import load_env_cfg; "
                      "[print(t, list(load_env_cfg(t).observations['actor'].terms)) for t in sys.argv[1:]]",
                      *[r["task"] for r in RUNS]],
                     capture_output=True, text=True)
print(res.stdout or res.stderr[-3000:])
assert res.returncode == 0, "task registration failed"
"""

nb02 = notebook([
  md("""
# 02: Blind test (G1 velocity tracking without true velocity or height map)

Same as notebook 01, with one change: the policy no longer sees the true base linear velocity
(a real G1 cannot measure it) or, on rough ground, the terrain height map. The critic still
sees both. Flat runs on GPU 0, rough on GPU 1. Results are zipped as
`flat_blind_YYYYMMDD.zip` and `rough_blind_YYYYMMDD.zip`.

Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.
Run with **Save Version > Save & Run All (Commit)**.
"""),
  code(TRAIN_PARAMS_BLIND),
  code(SETUP),
  code(EGL_CHECK),
  code(LAUNCHER),
  code(TASKS),
  code(TRAIN_RUN),
  code(TRAIN_PACK),
])

# Notebook 02b: the blind test again with another seed and the full 8 h, to see how much of
# a blind-vs-baseline difference is seed noise, and where blind training ends up.
TRAIN_PARAMS_BLIND_SEED43 = re.sub(
  r"TRAIN_HOURS = .*", "TRAIN_HOURS = 8.0", TRAIN_PARAMS_BLIND
).replace('name="flat_blind"', 'name="flat_blind_s43"').replace(
  'name="rough_blind"', 'name="rough_blind_s43"'
).replace("SEED = 42", "SEED = 43")
assert "SEED = 43" in TRAIN_PARAMS_BLIND_SEED43 and "TRAIN_HOURS = 8.0" in TRAIN_PARAMS_BLIND_SEED43

nb02b = notebook([
  md("""
# 02b: Blind test, seed 43, 8 hours

Notebook 02 with a different random seed (43 instead of 42) and the full 8 h of the
20 Dec baselines. Results: `flat_blind_s43_YYYYMMDD.zip`, `rough_blind_s43_YYYYMMDD.zip`.

Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.
Run with **Save Version > Save & Run All (Commit)**.
"""),
  code(TRAIN_PARAMS_BLIND_SEED43),
  code(SETUP),
  code(EGL_CHECK),
  code(LAUNCHER),
  code(TASKS),
  code(TRAIN_RUN),
  code(TRAIN_PACK),
])

# Notebook 03: our task (humanoid_task/g1_walk.py), with and without actor history.
TRAIN_PARAMS_WALK = r"""
# Parameters. Edit here only.
RUNS = [
    # Blind actor, flat/rough/slope/stairs mix, full randomization (see docs/notes/task-spec.md).
    # Same task twice; the second actor also sees the previous 4 frames (480 inputs instead of 96).
    dict(task="Humanoid-G1-Walk", name="walk", gpu=0, num_envs=2048),
    dict(task="Humanoid-G1-Walk-Hist", name="walk_hist", gpu=1, num_envs=2048),
]
MIN_ENVS = 1024
MAX_ITERATIONS = 30000
TRAIN_HOURS = 8.0
SAVE_INTERVAL = 250
VIDEO = True
VIDEO_EVERY_ITERS = 5000
VIDEO_STEPS = 300
SEED = 42
"""

nb03 = notebook([
  md("""
# 03: Our walking task, with and without observation history

Trains `Humanoid-G1-Walk` (GPU 0) and `Humanoid-G1-Walk-Hist` (GPU 1) from `humanoid_task/g1_walk.py`:
a blind actor (IMU angular velocity, gravity direction, joint positions and velocities, last
action, command), a terrain curriculum over flat, rough, wave, slopes and stairs that does not
promote robots that fell, and randomized friction, masses, payload, centre of mass, PD gains,
encoder bias, pushes, sensor noise, sensor delay and action delay; the yaw tracking reward
counts yaw rate only. The two runs differ only in
whether the actor sees the last 5 frames. Results: `walk_YYYYMMDD.zip`, `walk_hist_YYYYMMDD.zip`.

Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.
Run with **Save Version > Save & Run All (Commit)**.
"""),
  code(TRAIN_PARAMS_WALK),
  code(SETUP),
  code(EGL_CHECK),
  code(LAUNCHER),
  code(TASKS),
  code(TRAIN_RUN),
  code(TRAIN_PACK),
])

# Notebook 04: the 22 Dec walk runs learned to stand instead of walk (day 04 lesson). Two
# tests: our task without randomization from scratch (also the planned ablation), and our
# task with full randomization starting from a policy that already walks (blind seed 43,
# rough, 21 Dec). That policy has the same actor and critic inputs as our task.
WARM_CKPT = REPO / "runs/kaggle_g1_blind_s43/2026-12-21_10-42-34_rough_blind_s43/model_9959.pt"
WARM_RUN_DIR = "blind43_rough_source"  # must not end in a run name (TRAIN_PACK globs *_<name>)

TRAIN_PARAMS_WALK2 = r"""
# Parameters. Edit here only.
RUNS = [
    # Our task, no randomization at all, from scratch. Does it learn to walk?
    dict(task="Humanoid-G1-Walk-NoDR", name="walk_nodr", gpu=0, num_envs=2048),
    # Our task, full randomization, starting from the blind seed 43 rough policy (iteration 9959).
    # Does a policy that already walks keep walking under the added randomization?
    dict(task="Humanoid-G1-Walk", name="walk_warm", gpu=1, num_envs=2048,
         extra_args=("--agent.resume", "True", "--agent.load-run", "blind43_rough_source",
                     "--agent.load-checkpoint", "model_9959.pt")),
]
MIN_ENVS = 1024
MAX_ITERATIONS = 30000
TRAIN_HOURS = 8.0
SAVE_INTERVAL = 250
VIDEO = True
VIDEO_EVERY_ITERS = 5000
VIDEO_STEPS = 300
SEED = 42
"""

WARM_START = f"""
# Copy the warm-start checkpoint (attached as a Kaggle dataset; a notebook must be under 1 MB)
# to where mjlab's --agent.resume looks for it: <log root>/<experiment>/<load-run>/<checkpoint>.
import glob, hashlib, shutil
found = glob.glob("/kaggle/input/**/model_9959.pt", recursive=True)
assert found, "warm-start dataset not attached (see kaggle/push_kernel.sh)"
ckpt = OUT / "logs" / "g1_velocity" / {WARM_RUN_DIR!r} / "model_9959.pt"
ckpt.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(found[0], ckpt)
assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == {hashlib.sha256(WARM_CKPT.read_bytes()).hexdigest()!r}
print("warm-start checkpoint:", found[0], "->", ckpt, ckpt.stat().st_size, "bytes")
"""

nb04 = notebook([
  md("""
# 04: Our walking task, without randomization and warm-started

The 22 Dec runs of `Humanoid-G1-Walk` learned to stand still instead of walking. Two tests:
- GPU 0: `Humanoid-G1-Walk-NoDR` from scratch (no randomization, noise, delay or pushes).
- GPU 1: `Humanoid-G1-Walk` (full randomization) starting from the blind seed 43 rough policy,
  which already walks. The checkpoint comes from an attached private dataset.

Results: `walk_nodr_YYYYMMDD.zip`, `walk_warm_YYYYMMDD.zip`.

Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.
Run with **Save Version > Save & Run All (Commit)**.
"""),
  code(TRAIN_PARAMS_WALK2),
  code(SETUP),
  code(EGL_CHECK),
  code(LAUNCHER),
  code(TASKS),
  code(WARM_START),
  code(TRAIN_RUN),
  code(TRAIN_PACK),
])

# Notebook 05 (26 Dec): walk_warm walks; walk_nodr (from scratch) stood like the randomized
# runs, so randomization was not why our task stood. The yaw-only tracking term pays a
# standing robot about 1.3 of 2 per second alive (stock term: about 0.2), a large alive
# bonus. GPU 0: the ablation arm, NoDR warm-started from the same checkpoint as walk_warm.
# GPU 1: NoDR from scratch with the stock yaw term, a one-variable test against walk_nodr.
TRAIN_PARAMS_WALK3 = r"""
# Parameters. Edit here only.
RUNS = [
    # Ablation arm: no randomization, started from the same policy as walk_warm (blind seed 43,
    # iteration 9959). walk_warm is the arm with randomization.
    dict(task="Humanoid-G1-Walk-NoDR", name="walk_nodr_warm", gpu=0, num_envs=2048,
         extra_args=("--agent.resume", "True", "--agent.load-run", "blind43_rough_source",
                     "--agent.load-checkpoint", "model_9959.pt")),
    # Cause test: walk_nodr with mjlab's original yaw term (yaw, roll and pitch rate). If this
    # walks and walk_nodr stood, the yaw-only term caused standing.
    dict(task="Humanoid-G1-Walk-NoDR-StockYaw", name="walk_nodr_stockyaw", gpu=1, num_envs=2048),
]
MIN_ENVS = 1024
MAX_ITERATIONS = 30000
TRAIN_HOURS = 8.0
SAVE_INTERVAL = 250
VIDEO = True
VIDEO_EVERY_ITERS = 5000
VIDEO_STEPS = 300
SEED = 42
"""

nb05 = notebook([
  md("""
# 05: Ablation arm (no randomization, warm-started) and the yaw reward test

- GPU 0: `Humanoid-G1-Walk-NoDR` starting from the blind seed 43 rough policy, the same start as
  `walk_warm` (24 Dec), so the two differ only in randomization.
- GPU 1: `Humanoid-G1-Walk-NoDR-StockYaw` from scratch: `walk_nodr` with mjlab's original yaw
  tracking term. Tests whether our yaw-only term made from-scratch training stand still.

Results: `walk_nodr_warm_YYYYMMDD.zip`, `walk_nodr_stockyaw_YYYYMMDD.zip`.

Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.
Run with **Save Version > Save & Run All (Commit)**.
"""),
  code(TRAIN_PARAMS_WALK3),
  code(SETUP),
  code(EGL_CHECK),
  code(LAUNCHER),
  code(TASKS),
  code(WARM_START),
  code(TRAIN_RUN),
  code(TRAIN_PACK),
])

nb01 = notebook([
  md("""
# 01: Overnight baseline training (Unitree G1 velocity tracking, mjlab)

Trains mjlab's built-in G1 velocity tasks with PPO (RSL-RL): flat ground on GPU 0 and rough
ground on GPU 1, at the same time. Each run stops cleanly at `TRAIN_HOURS`, saves a final
checkpoint, and is zipped as `<run name>_YYYYMMDD.zip` in the Output panel. Each zip holds the
checkpoints (`model_*.pt`), the exported ONNX policy, TensorBoard logs, training videos,
the resolved configs (`params/`), `run_info.json` and `console.log`.

Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**.
Run with **Save Version > Save & Run All (Commit)** so it keeps running after you close the tab.
"""),
  code(TRAIN_PARAMS),
  code(SETUP),
  code(EGL_CHECK),
  code(LAUNCHER),
  code(TRAIN_RUN),
  code(TRAIN_PACK),
])

if __name__ == "__main__":
  for name, nb in [("00_setup_speed_test.ipynb", nb00), ("01_train_baselines.ipynb", nb01),
                   ("02_blind_test.ipynb", nb02),
                   ("02b_blind_seed43.ipynb", nb02b), ("03_walk.ipynb", nb03), ("04_walk_nodr_warm.ipynb", nb04),
                   ("05_ablation_yaw.ipynb", nb05)]:
    (HERE / name).write_text(json.dumps(nb, indent=1) + "\n")
    print("wrote", HERE / name)
