"""Resource accounting and cleanup for the training guard."""

import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import time

import pytest

from training import guard


def test_linux_accounts_for_descendants_and_gpu_allocations(tmp_path, monkeypatch):
    # Two live processes, one that exited during the sample, and an unrelated GPU job.
    for pid, rss in ((101, 1024), (102, 2048)):
        status = tmp_path / str(pid) / "status"
        status.parent.mkdir()
        status.write_text(f"Name:\tpython\nVmRSS:\t{rss} kB\n")
    monkeypatch.setattr(guard, "_PROC", tmp_path)
    monkeypatch.setattr(guard.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    def gpu_query(args, **kwargs):
        assert "--query-compute-apps=pid,used_gpu_memory" in args
        return subprocess.CompletedProcess(args, 0, "101, 4\n101, 6\n999, 9000\n", "")
    monkeypatch.setattr(guard.subprocess, "run", gpu_query)
    assert guard._linux_footprint_mb([101, 102, 103]) == 13.0


def test_linux_without_nvidia_still_accounts_for_cpu_memory(tmp_path, monkeypatch):
    status = tmp_path / "101" / "status"
    status.parent.mkdir()
    status.write_text("VmRSS:\t4096 kB\n")
    monkeypatch.setattr(guard, "_PROC", tmp_path)
    monkeypatch.setattr(guard.shutil, "which", lambda _: None)
    assert guard._linux_footprint_mb([101]) == 4.0


def test_linux_uses_available_memory_not_only_free_pages(tmp_path, monkeypatch):
    (tmp_path / "meminfo").write_text(
        "MemTotal:       64000000 kB\nMemFree:          100000 kB\nMemAvailable: 16000000 kB\n"
    )
    monkeypatch.setattr(guard, "_PROC", tmp_path)
    assert guard._linux_free_memory_pct() == 25.0


def test_linux_rejects_missing_system_memory_measurement(tmp_path, monkeypatch):
    (tmp_path / "meminfo").write_text("MemFree: 1000 kB\n")
    monkeypatch.setattr(guard, "_PROC", tmp_path)
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        guard._linux_free_memory_pct()


def _running(pid):
    try:
        # A killed grandchild can briefly remain a zombie until init reaps it.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(sys.platform != "linux", reason="checks process state through /proc")
def test_monitor_failure_stops_the_entire_launched_process_group(tmp_path, monkeypatch):
    pids_file = tmp_path / "pids.json"
    child = (
        "import json,os,subprocess,sys,time; from pathlib import Path; "
        "kid=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        f"Path({str(pids_file)!r}).write_text(json.dumps([os.getpid(),kid.pid])); "
        "time.sleep(30)"
    )
    monkeypatch.setattr(sys, "argv", ["guard", "--every", "0.01", "--", sys.executable, "-c", child])
    def fail_monitor(_):
        deadline = time.monotonic() + 5
        while not pids_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pids_file.exists(), "child did not start"
        raise RuntimeError("simulated measurement failure")
    monkeypatch.setattr(guard, "footprint_mb", fail_monitor)
    try:
        with pytest.raises(RuntimeError, match="simulated measurement failure"):
            guard.main()
        pids = json.loads(pids_file.read_text())
        deadline = time.monotonic() + 3
        while any(_running(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not any(_running(pid) for pid in pids), "monitor left a running child or grandchild"
    finally:
        # Keep a failing regression test from leaving sleepers on the developer's machine.
        if pids_file.exists():
            for pid in json.loads(pids_file.read_text()):
                try:
                    os.kill(pid, 9)
                except ProcessLookupError:
                    pass

def test_macos_keeps_footprint_and_memory_pressure_accounting(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    def memory_command(args, **kwargs):
        if args[0] == "footprint":
            output = "[101]: Process Footprint: 512 KB\n[102]: Process Footprint: 2 MB\nSummary Footprint: 2.5 MB\n"
        else:
            assert args == ["memory_pressure"]
            output = "System-wide memory free percentage: 37%\n"
        return subprocess.CompletedProcess(args, 0, output, "")
    monkeypatch.setattr(guard.subprocess, "run", memory_command)
    assert guard.footprint_mb([101, 102]) == 2.5
    assert guard.free_memory_pct() == 37.0

@pytest.mark.skipif(sys.platform != "linux", reason="checks process state through /proc")
def test_post_spawn_logging_failure_cleans_up_job(tmp_path, monkeypatch):
    pids_file = tmp_path / "logging-pids.json"
    child = (
        "import json,os,subprocess,sys,time; from pathlib import Path; "
        "kid=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        f"Path({str(pids_file)!r}).write_text(json.dumps([os.getpid(),kid.pid])); "
        "time.sleep(30)"
    )
    previous_term = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(sys, "argv", ["guard", "--every", "0.01", "--", sys.executable, "-c", child])
    def broken_stderr(_):
        deadline = time.monotonic() + 5
        while not pids_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        raise BrokenPipeError("stderr closed after spawn")
    monkeypatch.setattr(guard, "_log", broken_stderr)
    try:
        with pytest.raises(BrokenPipeError, match="stderr closed"):
            guard.main()
        assert pids_file.exists(), "child did not start"
        pids = json.loads(pids_file.read_text())
        deadline = time.monotonic() + 3
        while any(_running(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not any(_running(pid) for pid in pids), "startup error left a running child"
        assert signal.getsignal(signal.SIGTERM) == previous_term
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        if pids_file.exists():
            for pid in json.loads(pids_file.read_text()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.skipif(sys.platform != "linux", reason="checks process state through /proc")
@pytest.mark.parametrize("mode", ["sigterm", "parent_exit"])
def test_external_termination_or_child_exit_cleans_up_descendants(tmp_path, mode):
    pids_file = tmp_path / "external-pids.json"
    child = (
        "import json,os,subprocess,sys,time; from pathlib import Path; "
        "kid=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        f"Path({str(pids_file)!r}).write_text(json.dumps([os.getpid(),kid.pid])); "
        + ("time.sleep(30)" if mode == "sigterm" else "sys.exit(0)")
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "training.guard", "--every", "0.01", "--", sys.executable, "-c", child],
        cwd=Path(__file__).resolve().parents[2], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not pids_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pids_file.exists(), "child did not start"
        if mode == "sigterm":
            proc.terminate()
        _, stderr = proc.communicate(timeout=10)
        assert proc.returncode == (143 if mode == "sigterm" else 0), stderr
        pids = json.loads(pids_file.read_text())
        deadline = time.monotonic() + 3
        while any(_running(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not any(_running(pid) for pid in pids), "guard left a running descendant"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if pids_file.exists():
            for pid in json.loads(pids_file.read_text()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
