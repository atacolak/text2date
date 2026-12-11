"""Run a command inside resource limits, so text2date jobs never starve the machine.

    python -m training.guard -- uv run python -m training.model.model --train data/train_en.jsonl

- low priority (nice 10) and at most --threads CPU threads (torch, numpy, BLAS);
- on macOS, cap MPS allocations and measure the process tree's footprint (including Metal);
- on Linux, measure process-tree RSS plus NVIDIA allocations when nvidia-smi is available;
  --gpu-ratio does not cap CUDA, and summing RSS can count shared pages more than once;
- kill the job above --max-gb or when system available memory falls below --kill-below;
- stop the entire launched process group if monitoring fails or the guard is interrupted.
Memory limits are sampled, not hard allocation limits. Every action is logged to stderr.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

_PROC = Path("/proc")


def _log(msg: str) -> None:
    print(f"[guard {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def tree_pids(root: int) -> list[int]:
    out = subprocess.run(["ps", "-Ao", "pid=,ppid="], capture_output=True, text=True,
                         check=True, timeout=10).stdout
    kids: dict[int, list[int]] = {}
    for line in out.splitlines():
        pid, ppid = map(int, line.split())
        kids.setdefault(ppid, []).append(pid)
    pids, todo = [], [root]
    while todo:
        pid = todo.pop()
        pids.append(pid)
        todo += kids.get(pid, [])
    return pids


def _linux_footprint_mb(pids: list[int]) -> float:
    rss_kb = 0
    for pid in pids:
        try:
            status = (_PROC / str(pid) / "status").read_text()
        except FileNotFoundError:  # a process can exit between the tree and memory samples
            continue
        match = re.search(r"^VmRSS:\s+(\d+) kB", status, re.M)
        rss_kb += int(match[1]) if match else 0  # zombies have no VmRSS
    gpu_mb = 0.0
    if nvidia_smi := shutil.which("nvidia-smi"):
        out = subprocess.run(
            [nvidia_smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        wanted = set(pids)
        for line in out.splitlines():
            pid, memory = line.split(",", 1)
            if int(pid.strip()) in wanted:
                # Multiple GPUs can report the same PID; sum each allocation.
                # An unavailable measurement must fail monitoring rather than count as zero.
                gpu_mb += float(memory.strip())
    return rss_kb / 1024 + gpu_mb


def footprint_mb(pids: list[int]) -> float:
    if sys.platform == "linux":
        return _linux_footprint_mb(pids)
    # macOS footprint includes Metal memory, unlike RSS.
    out = subprocess.run(["footprint", *[f"-p{p}" for p in pids]], capture_output=True,
                         text=True, check=True, timeout=10).stdout
    units = {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1, "GB": 1024}
    return sum(float(n) * units[u] for n, u in re.findall(r"\[\d+\]: .*?Footprint: ([\d.]+) (B|KB|MB|GB)", out))


def _linux_free_memory_pct() -> float:
    info = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+) kB", (_PROC / "meminfo").read_text(), re.M)}
    total, available = info["MemTotal"], info["MemAvailable"]
    if total <= 0:
        raise ValueError("invalid MemTotal in /proc/meminfo")
    return 100.0 * available / total


def free_memory_pct() -> float:
    if sys.platform == "linux":
        return _linux_free_memory_pct()
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True,
                         check=True, timeout=10).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    if not m:
        raise ValueError("memory_pressure did not report free memory")
    return float(m[1])


def _stop_job(proc: subprocess.Popen) -> None:
    # Kill descendants even if the immediate child already exited.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=10)


def _terminate(signum, _frame) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gb", type=float, default=4.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu-ratio", default="0.05", help="macOS only: fraction of recommended MPS memory; no CUDA cap")
    ap.add_argument("--kill-below", type=float, default=12.0, help="kill the job when system available memory %% is under this")
    ap.add_argument("--kill-below-min-gb", type=float, default=1.0,
                    help="...but only if the job itself uses at least this much: killing a small job frees nothing")
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command")
    if sys.platform not in ("darwin", "linux"):
        ap.error("the training guard supports macOS and Linux")
    if a.every <= 0 or a.threads < 1 or a.max_gb <= 0:
        ap.error("--every and --max-gb must be positive; --threads must be at least 1")

    t = str(a.threads)
    env = os.environ | {"OMP_NUM_THREADS": t, "VECLIB_MAXIMUM_THREADS": t, "OPENBLAS_NUM_THREADS": t,
                        "MKL_NUM_THREADS": t, "TEXT2DATE_TORCH_THREADS": t}
    if sys.platform == "darwin":
        env |= {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": a.gpu_ratio,
                "PYTORCH_MPS_LOW_WATERMARK_RATIO": str(float(a.gpu_ratio) * 0.8)}
    previous_term = signal.signal(signal.SIGTERM, _terminate)
    proc = None
    peak = 0.0
    try:
        proc = subprocess.Popen(["nice", "-n", "10", *cmd], env=env, start_new_session=True)
        accounting = (f"footprint including Metal; MPS ratio {a.gpu_ratio}" if sys.platform == "darwin"
                      else "RSS plus NVIDIA allocations when available; CUDA not capped")
        _log(f"pid {proc.pid}: max {a.max_gb} GB ({accounting}), {a.threads} threads, "
             f"killed if the machine has under {a.kill_below}% available memory")
        while proc.poll() is None:
            time.sleep(a.every)
            if proc.poll() is not None:
                break
            mb = footprint_mb(tree_pids(proc.pid))
            peak = max(peak, mb)
            free = free_memory_pct()
            why = (f"job memory {mb:.0f} MB over {a.max_gb} GB" if mb > a.max_gb * 1024
                   else f"machine available memory {free:.0f}% under {a.kill_below}%"
                   if free < a.kill_below and mb >= a.kill_below_min_gb * 1024 else "")
            if why:
                _log(f"{why}: killing the job")
                break
    except BaseException:
        _log("monitor failed or interrupted: stopping the job")
        raise
    finally:
        try:
            if proc is not None:
                _stop_job(proc)
        finally:
            signal.signal(signal.SIGTERM, previous_term)
    code = proc.returncode
    _log(f"exit {code}, peak accounted memory {peak:.0f} MB")
    sys.exit(code if code >= 0 else 1)


if __name__ == "__main__":
    main()
