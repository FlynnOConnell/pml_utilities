"""GPU compute monitoring and on/off control.

Reports per-device memory (total/used/free) and per-process VRAM, and
provides a single switch for whether CUDA compute is used.

Two concerns, kept separate:

monitoring
    ``gpu_devices()``   per-device memory + utilization (nvidia-smi).
    ``gpu_processes()`` per-process VRAM. On Windows (WDDM) nvidia-smi
                        cannot report per-process memory, so we read the
                        same GPU performance counters Task Manager uses.
    ``format_gpu_report()`` text block for the CLI and GUI.

control
    A single env var ``MBO_GPU`` drives ``CUDA_VISIBLE_DEVICES``, which
    every CUDA consumer (torch / cupy / cellpose) honours — including
    spawned worker subprocesses, which inherit the environment.
        MBO_GPU=0 / off / cpu   -> CUDA_VISIBLE_DEVICES="" (force CPU)
        MBO_GPU=1 / on / auto    -> leave device visibility unchanged
        MBO_GPU=N / "0,1"        -> CUDA_VISIBLE_DEVICES=N (pin device)

This module has no heavy imports at module load; everything is lazy.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Any

_SMI_TIMEOUT = 5
# keeps subprocess calls from flashing a console on Windows
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
_OFF_TOKENS = ("0", "off", "false", "no", "cpu", "none")


def _run(cmd: list[str], timeout: int = _SMI_TIMEOUT) -> str | None:
    """Run a command, return stdout or None on any failure."""
    try:
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def has_nvidia_smi() -> bool:
    """True if nvidia-smi is callable (an NVIDIA driver is present)."""
    return (
        _run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]) is not None
    )


def driver_cuda() -> str | None:
    """Highest CUDA version the installed NVIDIA driver supports, e.g. "12.4"."""
    out = _run(["nvidia-smi"])
    if not out:
        return None
    # driver 615 prints "CUDA UMD Version" where earlier ones print "CUDA Version"
    found = re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", out)
    return found.group(1) if found else None


def _smi_number(s: str) -> float | None:
    """A numeric nvidia-smi field, or None for ``[N/A]`` and other non-numbers."""
    try:
        return float(s.strip())
    except ValueError:
        return None


def _smi_text(s: str) -> str | None:
    """A text nvidia-smi field, or None for ``[N/A]`` (the driver model off Windows) and ``Not Supported``."""
    s = s.strip().strip("[]").strip()
    if not s or s.upper() in ("N/A", "NA", "NOT SUPPORTED"):
        return None
    return s


def gpu_devices() -> list[dict[str, Any]]:
    """Per-device memory and utilization.

    Returns one dict per device with keys: index, name, total_mb, used_mb,
    free_mb, util_pct, temp_c, driver_model, driver_model_pending, compute_cap.
    The driver model is "WDDM"/"TCC" on Windows and None elsewhere (Linux
    reports N/A); compute_cap is the card's compute capability, e.g. "6.1".
    Empty list if no NVIDIA GPU / driver.
    """
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free,"
            "utilization.gpu,temperature.gpu,driver_model.current,"
            "driver_model.pending,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    devices = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx, name, total, used, free, util, temp = parts[:7]
        try:
            index = int(idx)
        except ValueError:
            continue
        devices.append(
            {
                "index": index,
                "name": name,
                "total_mb": _smi_number(total),
                "used_mb": _smi_number(used),
                "free_mb": _smi_number(free),
                "util_pct": _smi_number(util),
                "temp_c": _smi_number(temp),
                "driver_model": _smi_text(parts[7]) if len(parts) > 7 else None,
                "driver_model_pending": _smi_text(parts[8]) if len(parts) > 8 else None,
                "compute_cap": _smi_text(parts[9]) if len(parts) > 9 else None,
            }
        )
    return devices


def _gpu_processes_windows() -> list[dict[str, Any]]:
    """Per-process dedicated VRAM via Windows GPU performance counters.

    nvidia-smi cannot report per-process memory under the Windows display
    driver (WDDM); the '\\GPU Process Memory(*)\\Dedicated Usage' counter
    is what Task Manager reads. Instance names encode the pid, e.g.
    'pid_23584_luid_0x..._phys_0'. A process can have several instances;
    they are summed per pid. Process names come from Get-Process in the same
    call, ``?`` when it has none.
    """
    ps = (
        "$n=@{}; Get-Process | ForEach-Object { $n[$_.Id]=$_.ProcessName }; "
        "(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' "
        "-ErrorAction SilentlyContinue).CounterSamples | "
        "Where-Object {$_.CookedValue -gt 0} | ForEach-Object { "
        "if ($_.InstanceName -match 'pid_(\\d+)_') { $p=[int]$Matches[1]; "
        "$nm=$n[$p]; if (-not $nm) {$nm='?'}; "
        "'{0};{1};{2}' -f $p,$nm,[int64]$_.CookedValue } }"
    )
    out = _run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=15
    )
    if not out:
        return []

    by_pid: dict[int, int] = {}
    names: dict[int, str] = {}
    for line in out.splitlines():
        parts = line.strip().split(";")
        if len(parts) != 3:
            continue
        try:
            pid = int(parts[0])
            val = int(parts[2])
        except ValueError:
            continue
        by_pid[pid] = by_pid.get(pid, 0) + val
        names[pid] = parts[1]

    procs = [
        {
            "pid": pid,
            "name": names[pid],
            "used_mb": b / (1024 * 1024),
            "device": None,
        }
        for pid, b in by_pid.items()
    ]
    procs.sort(key=lambda p: p["used_mb"], reverse=True)
    return procs


def _gpu_processes_nvsmi() -> list[dict[str, Any]]:
    """Per-process VRAM via nvidia-smi (Linux / datacenter TCC driver)."""
    out = _run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    procs = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid_s, name, mem_s = parts[:3]
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        procs.append(
            {
                "pid": pid,
                "name": name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
                "used_mb": _smi_number(mem_s),
                "device": None,
            }
        )
    procs.sort(key=lambda p: (p["used_mb"] is None, -(p["used_mb"] or 0)))
    return procs


def gpu_processes() -> list[dict[str, Any]]:
    """Per-process VRAM, platform-aware.

    Returns dicts with keys: pid, name, used_mb, device. On Windows uses
    GPU performance counters; elsewhere uses nvidia-smi compute-apps.
    """
    if sys.platform == "win32":
        return _gpu_processes_windows()
    return _gpu_processes_nvsmi()


def _adapter_summary(adapter: Any) -> str:
    """Short label for a wgpu adapter, e.g. 'NVIDIA RTX A4000 (DiscreteGPU) via Vulkan'."""
    return adapter.summary


def render_gpu(live_adapter: Any | None = None) -> dict[str, Any] | None:
    """The wgpu adapter fastplotlib renders with.

    Pass ``live_adapter`` (``fig.renderer.device.adapter``) for ground truth
    — that is the only reliable source inside a running GUI. Without it this
    enumerates adapters and resolves the persisted ``gpu_index`` preference
    (falling back to wgpu's default); only safe to call outside an active
    render frame (e.g. the CLI).
    """
    if live_adapter is not None:
        adapter, source, idx = live_adapter, "live", None
    else:
        try:
            import fastplotlib as fpl

            adapters = fpl.enumerate_adapters()
        except Exception:
            return None
        if not adapters:
            return None
        try:
            from mbo_utilities.preferences import get_gpu_index

            idx = get_gpu_index()
        except Exception:
            idx = -1
        source = "preference"
        if not (0 <= idx < len(adapters)):
            idx, source = 0, "auto"
            try:
                import wgpu

                default_info = wgpu.gpu.request_adapter_sync().info
                idx = [a.info for a in adapters].index(default_info)
            except Exception:
                pass
        adapter = adapters[idx]
    return {
        "summary": adapter.summary,
        "name": adapter.info["device"],
        "type": adapter.info["adapter_type"],
        "source": source,
        "index": idx,
    }


def compute_gpu() -> dict[str, Any]:
    """The device suite2p / cellpose / cupy compute would use.

    Reflects the CUDA_VISIBLE_DEVICES policy: when compute is disabled this
    is CPU; otherwise it is the first visible CUDA device, named from
    nvidia-smi (or torch if already imported). The suite2p torch_device
    dropdown can still override a single run to CPU/MPS.
    """
    if gpu_compute_disabled():
        return {
            "backend": "cpu",
            "enabled": False,
            "name": "CPU (forced via env)",
            "index": None,
            "torch_index": None,
        }

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    phys = 0
    if cvd:
        first = cvd.split(",")[0].strip()
        if first.isdigit():
            phys = int(first)

    name = None
    for d in gpu_devices():
        if d["index"] == phys:
            name = d["name"]
            break

    torch_index = 0
    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                torch_index = torch.cuda.current_device()
                name = torch.cuda.get_device_name(torch_index)
        except Exception:
            pass

    if name is None:
        return {
            "backend": "cpu",
            "enabled": False,
            "name": "CPU (no CUDA device)",
            "index": None,
            "torch_index": None,
        }
    return {
        "backend": "cuda",
        "enabled": True,
        "name": name,
        "index": phys,
        "torch_index": torch_index,
    }


def gpu_compute_disabled() -> bool:
    """True if CUDA compute is turned off via env (CVD empty/-1 or MBO_GPU off)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() in ("", "-1"):
        return True
    raw = os.environ.get("MBO_GPU")
    return raw is not None and raw.strip().lower() in _OFF_TOKENS


def apply_gpu_policy(value: str | int | bool | None = None) -> str | None:
    """Resolve MBO_GPU (or an explicit value) into CUDA_VISIBLE_DEVICES.

    Call once at process startup, before torch/cupy import. Returns the
    CUDA_VISIBLE_DEVICES string that was set, or None if left unchanged.

    value None reads the MBO_GPU env var. Accepted values:
        falsey ("0"/"off"/"false"/"no"/"cpu"/"none") -> force CPU ("")
        "1"/"on"/"true"/"auto"/"gpu" or unset         -> unchanged
        an int or device list like "0,1"              -> pin those devices
    """
    if value is None:
        value = os.environ.get("MBO_GPU")
    if value is None:
        return None
    token = str(value).strip().lower()
    if token in ("", "auto", "1", "on", "true", "yes", "gpu"):
        return None
    if token in _OFF_TOKENS:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return ""
    # PCI bus order so the index matches nvidia-smi (CUDA defaults to FASTEST_FIRST)
    if re.fullmatch(r"\d+(,\d+)*", token):
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ["CUDA_VISIBLE_DEVICES"] = token
        return token
    return None


def apply_persisted_compute_gpu() -> str | None:
    """Apply the saved ``compute_gpu`` preference to CUDA_VISIBLE_DEVICES.

    Single source for resolving the GUI's File > Options compute-GPU choice:
    ``MBO_GPU`` env wins; otherwise the persisted pref — a digit pins that
    device (PCI-bus order so it matches nvidia-smi), 'cpu' forces CPU, 'auto'
    leaves visibility unchanged. Lets ``mbo gpu`` (and any CLI) report the GPU
    picked in the GUI. Returns the CUDA_VISIBLE_DEVICES string set, or None.
    """
    raw = os.environ.get("MBO_GPU")
    if raw:
        return apply_gpu_policy(raw)
    try:
        from mbo_utilities.preferences import get_compute_gpu

        pref = get_compute_gpu().strip()
    except Exception:
        return None
    # a bare device index pins it (apply_gpu_policy would misread "0"/"1")
    if pref.isdigit():
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ["CUDA_VISIBLE_DEVICES"] = pref
        return pref
    return apply_gpu_policy(pref)


def format_gpu_report(show_processes: bool = False, top: int = 12) -> str:
    """Human-readable report: render GPU, compute GPU, device memory.

    Per-process VRAM is included only when ``show_processes`` is True.
    """
    lines: list[str] = []
    rg = render_gpu()
    if rg is not None:
        tag = {"live": "", "preference": " (selected)", "auto": " (wgpu default)"}.get(
            rg["source"], ""
        )
        lines.append(f"Render GPU  (fastplotlib): {rg['summary']}{tag}")
    cg = compute_gpu()
    if cg["enabled"]:
        lines.append(
            f"Compute GPU (suite2p/cellpose/cupy): {cg['name']}  (cuda:{cg['torch_index']})"
        )
    else:
        lines.append(f"Compute GPU (suite2p/cellpose/cupy): {cg['name']}")

    devices = gpu_devices()
    if not devices:
        lines.append("")
        if not has_nvidia_smi():
            lines.append("No NVIDIA GPU detected (nvidia-smi not found).")
        else:
            lines.append("nvidia-smi returned no devices.")
        return "\n".join(lines)

    lines.append("")
    lines.append("Device memory:")
    for d in devices:
        total = d["total_mb"] or 0
        used = d["used_mb"] or 0
        free = d["free_mb"] or 0
        pct = (used / total * 100) if total else 0
        extra = []
        if d["util_pct"] is not None:
            extra.append(f"util {d['util_pct']:.0f}%")
        if d["temp_c"] is not None:
            extra.append(f"{d['temp_c']:.0f}C")
        extra_s = (", " + ", ".join(extra)) if extra else ""
        lines.append(
            f"  GPU {d['index']}: {d['name']} - {used:.0f}/{total:.0f} MB "
            f"used ({pct:.0f}%), {free:.0f} MB free{extra_s}"
        )

    if show_processes:
        procs = gpu_processes()
        lines.append("")
        if not procs:
            lines.append("Processes: none reported.")
        else:
            lines.append(f"Processes (top {min(top, len(procs))} by VRAM):")
            lines.append(f"  {'PID':>7}  {'VRAM':>10}  NAME")
            for p in procs[:top]:
                mem = p["used_mb"]
                mem_s = f"{mem:.0f} MB" if mem is not None else "n/a"
                lines.append(f"  {p['pid']:>7}  {mem_s:>10}  {p['name']}")
            if sys.platform == "win32":
                lines.append(
                    "  (per-process VRAM from Windows GPU counters; "
                    "matches Task Manager)"
                )
    return "\n".join(lines)
