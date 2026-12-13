"""Windows that run in a process of their own, so they never share the Studio's imgui context."""

from __future__ import annotations

import json
import subprocess
import sys
import sysconfig
import time
from datetime import datetime
from pathlib import Path

import psutil

from mbo_utilities.preferences import get_mbo_dirs


# each takes this environment's site-packages as its first argument
TKAGG = "import site, sys; site.addsitedir(sys.argv[1]); from matplotlib.backends import _tkagg"
RUN_MODULE = (
    "import runpy, site, sys; site.addsitedir(sys.argv[1]); module = sys.argv[2]; del sys.argv[1:3]; "
    "runpy.run_module(module, run_name='__main__', alter_sys=True)"
)


def tk_python() -> str:
    """An interpreter in which matplotlib draws on Tk: this one, else an installed uv Python of the same minor version.

    Some of uv's builds (3.12.9) link Tk into the interpreter, where matplotlib's
    Tk canvas cannot reach it; a later build runs this environment's packages.
    """
    site_packages = sysconfig.get_path("purelib")
    if subprocess.run([sys.executable, "-c", TKAGG, site_packages], capture_output=True).returncode == 0:
        return sys.executable
    listed = subprocess.run(
        ["uv", "python", "list", "--only-installed", "--output-format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    minor = f"{sys.version_info.major}.{sys.version_info.minor}."
    for found in json.loads(listed.stdout):
        if found["implementation"] != "cpython" or not found["version"].startswith(minor):
            continue
        if subprocess.run([found["path"], "-c", TKAGG, site_packages], capture_output=True).returncode == 0:
            return found["path"]
    raise RuntimeError(
        f"no Python {minor.rstrip('.')} here opens a matplotlib Tk window; `uv python install {minor.rstrip('.')}` adds one"
    )


def launch_window(module: str, args: list[str], log_name: str, python: str = sys.executable) -> int:
    """Run ``python -m <module> <args>`` detached and return its pid.

    The window outlives the viewer that opened it; its output goes to
    ``~/.mbo/logs/<stamp>_<log_name>.log``. Another interpreter as ``python``
    (:func:`tk_python`) runs the module on this environment's packages.
    """
    cmd = [python, "-m", module, *args]
    if python != sys.executable:
        cmd = [python, "-c", RUN_MODULE, sysconfig.get_path("purelib"), module, *args]
    if sys.platform == "win32" and python.endswith("python.exe"):
        # no console window beside the new one
        pythonw = python[:-10] + "pythonw.exe"
        if Path(pythonw).exists():
            cmd[0] = pythonw
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = get_mbo_dirs()["logs"] / f"{stamp}_{log_name}.log"
    with log_file.open("a", encoding="utf-8") as out:
        if sys.platform == "win32":
            proc = subprocess.Popen(
                cmd,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
            )
        else:
            proc = subprocess.Popen(
                cmd,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
            )
    return proc.pid


class LaunchedWindow:
    """A window :func:`launch_window` started, watched from a draw loop.

    ``what`` names it in the message a crash leaves (``QC viewer``).
    """

    def __init__(self, pid: int, log_name: str, what: str):
        self.pid, self.log_name, self.what = pid, log_name, what
        self._checked = 0.0

    def poll(self) -> str | None:
        """None while the window runs; once it has exited, ``""`` or, when it
        died on a traceback, its last line and log. Looks at most once a second.
        """
        if time.monotonic() - self._checked < 1.0:
            return None
        self._checked = time.monotonic()
        try:
            if psutil.Process(self.pid).status() != psutil.STATUS_ZOMBIE:
                return None
        except psutil.NoSuchProcess:
            pass
        logs = sorted(get_mbo_dirs()["logs"].glob(f"*_{self.log_name}.log"))
        text = logs[-1].read_text(encoding="utf-8", errors="replace") if logs else ""
        if "Traceback" not in text:
            return ""
        last = [line for line in text.splitlines() if line.strip()][-1]
        return f"{self.what} failed: {last} (log: {logs[-1]})"
