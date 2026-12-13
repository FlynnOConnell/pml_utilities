"""The Studio's side of its Intan window: the window is a process of its own, kept on the recording on screen and the playhead.

:class:`IntanLink` finds the Intan recording made with the recording on screen
(``arrays.intan.find_intan``), opens ``gui/intan_app.py`` on it and tells it,
over a socket on this machine, the recording on screen and the playhead's
time; the window answers with the time its cursor was dragged to.
"""

from __future__ import annotations

import json
import select
import socket
from multiprocessing.connection import Connection
from typing import Any

from mbo_utilities import log
from mbo_utilities.arrays.intan import find_intan, intan_clock
from mbo_utilities.gui.launch import LaunchedWindow, launch_window
from mbo_utilities.gui.widgets.widget_toggles import set_widget_enabled, widget_enabled
from mbo_utilities.lazy_array import base_array
from mbo_utilities.preferences import get_intan_zone

__all__ = ["IntanLink", "draw_intan_window", "open_intan_view", "scan_message"]

logger = log.get("gui.intan")


def scan_message(arr) -> dict:
    """``arr`` as the Intan window is told it: its Intan recording's first file, its start on the Intan computer's clock, its length in seconds."""
    started = arr.metadata.get("start_time")
    started = intan_clock(started, get_intan_zone()) if started else None
    found = None
    if started is not None and arr.source_path is not None:
        found = find_intan(arr.source_path, started)
    return {
        "intan": None if found is None else str(found),
        "started": None if started is None else started.isoformat(),
        "seconds": arr.nt / arr.fs if arr.fs else None,
    }


class IntanLink:
    """The Studio's Intan window: its process, the socket to it and the recording on screen it was last told."""

    def __init__(self, parent: Any):
        self.parent = parent
        self.window: LaunchedWindow | None = None
        self.server: socket.socket | None = None
        self.connection: Connection | None = None
        self.scan: dict = {}
        self._shown = None
        self._sent = None

    def open(self, path=None) -> None:
        """Open the window, on ``path`` when a recording is opened by hand; one already open is told to show ``path``."""
        if path is not None:
            self.scan = {**self.scan, "intan": str(path)}
        if self.window is not None:
            return
        self.server = socket.create_server(("127.0.0.1", 0))
        args = ["--studio", str(self.server.getsockname()[1])]
        self.window = LaunchedWindow(
            launch_window("mbo_utilities.gui.intan_app", args, "intan"), "intan", "Intan window"
        )

    def close(self) -> None:
        """Drop the socket; the window closes when it finds it gone."""
        for held in (self.connection, self.server):
            if held is not None:
                held.close()
        self.window = self.server = self.connection = self._sent = None

    def update(self) -> None:
        """Once a frame: the window opened for a recording that has an Intan recording, told what changed, its seeks taken."""
        arr = base_array(self.parent.image_widget.data[0])
        if arr is not self._shown:
            self._shown = arr
            self.scan = scan_message(arr)
            if self.scan["intan"] is not None:
                self.open()
        if self.window is None:
            return
        if self.connection is None:
            if self.window.poll() is not None:
                raise EOFError("the Intan window closed before it reached the Studio")
            if not select.select([self.server], [], [], 0)[0]:
                return
            accepted, _ = self.server.accept()
            self.server.close()
            self.server = None
            self.connection = Connection(accepted.detach())
        message = {**self.scan, "time": self.parent.playhead.time}
        if message != self._sent:
            self.connection.send_bytes(json.dumps(message).encode())
            self._sent = message
        while self.connection.poll():
            self.parent.playhead.seek(json.loads(self.connection.recv_bytes()), source=self)


def intan_link(parent: Any) -> IntanLink:
    """The host's link to its Intan window, made on first use."""
    if parent._intan_view is None:
        parent._intan_view = IntanLink(parent)
    return parent._intan_view


def open_intan_view(parent: Any, path) -> None:
    """Show the Intan recording ``path`` is part of in the host's Intan window."""
    set_widget_enabled("intan", True)
    intan_link(parent).open(path)


def draw_intan_window(parent: Any) -> None:
    """Keep the Intan window on the recording on screen while the Widgets menu's Intan is on; off, or the window closed, the link is dropped."""
    if not widget_enabled("intan"):
        if parent._intan_view is not None:
            parent._intan_view.close()
            parent._intan_view = None
        return
    try:
        intan_link(parent).update()
    except (EOFError, OSError, ValueError) as e:
        logger.info(f"Intan window: {e or 'closed'}")
        parent._intan_view.close()
        parent._intan_view = None
        set_widget_enabled("intan", False)
