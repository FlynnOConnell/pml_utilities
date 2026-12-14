"""A client of the FemtoAPI server inside MESc, over a plain websocket: one text command out, one text reply back.

The vendor's ``femtoapi`` package is built for Python 3.6 to 3.10 on Windows only, so this talks the
"simple WebSocket" protocol of the FemtoAPI 2.0 manual instead: connect to the server (``ws://localhost:8888``,
the address MES itself uses on the rig; the manual's Python tutorial adds ``/websocket``), send a command as
text, receive its result as text. The protocol carries no request id, so a reply that does not come in time
ends the connection: a late one would otherwise be taken for the next command's. Commands that carry binary data
(``read(Raw)ChannelDataToClientsBlob``, ``write(Raw)ChannelDataFromAttachment``) do not work over it;
``read(Raw)ChannelDataJSON`` does.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from mbo_utilities import log

try:
    import websockets.sync.client
except ImportError as e:
    raise ImportError('the FemtoAPI client needs websockets: uv pip install "websockets>=13"') from e

__all__ = ["READ_ONLY_PREFIXES", "URL", "Exchange", "FemtoSession", "changed_paths", "is_read_only"]

logger = log.get("femto_api")

URL = "ws://localhost:8888"
READ_ONLY_PREFIXES = ("get", "read", "is", "has")
IDLE_LISTEN_S = 0.05
REPLY_TIMEOUT_S = 30.0
REPLY_KEPT = 20_000  ## characters of a reply written to the capture file; a channel read can be megabytes


@dataclass
class Exchange:
    """One command sent to MESc and what came back; ``command`` is empty for a message MESc sent unasked."""

    at: str  ## wall clock when it was sent, ISO
    command: str
    reply: str = ""
    seconds: float = 0.0  ## send to reply
    error: str = ""
    tag: str = ""  ## what the sender wants to do with the reply
    value: object = None  ## the reply as JSON, None when it is not JSON


def is_read_only(command: str) -> bool:
    """True when every call in ``command`` is a FemtoAPI getter or reader, so sending it changes nothing in MESc."""
    calls = [part.split("(")[0].rsplit(".", 1)[-1].strip() for part in command.split(";") if "(" in part]
    return bool(calls) and all(call.startswith(READ_ONLY_PREFIXES) for call in calls)


def changed_paths(before, after, path: str = "") -> list[str]:
    """The paths at which two JSON values differ, as ``a/b/3 = new value``; a container that appeared or went is one line."""
    if type(before) is not type(after) or not isinstance(after, (dict, list)):
        return [] if before == after else [f"{path or '/'} = {json.dumps(after)[:120]}"]
    keys = range(max(len(before), len(after))) if isinstance(after, list) else sorted(before.keys() | after.keys())
    found = []
    for key in keys:
        here = f"{path}/{key}"
        inside_before = key < len(before) if isinstance(after, list) else key in before
        inside_after = key < len(after) if isinstance(after, list) else key in after
        if inside_before and inside_after:
            found.extend(changed_paths(before[key], after[key], here))
        elif inside_after:
            found.append(f"{here} added: {json.dumps(after[key])[:120]}")
        else:
            found.append(f"{here} removed")
    return found


class FemtoSession:
    """One connection to MESc on a thread of its own: commands go in with ``send``, every exchange comes out of ``poll``.

    Each exchange is also appended to ``capture`` as one JSON line, so a session at the microscope can be read afterwards.
    """

    def __init__(self, url: str = URL, capture: Path | None = None):
        self.url = url
        self.capture = capture
        self.connected = False
        self.error = ""
        self._last_reply: dict = {}  ## command -> its last reply, so an unchanged reply is not written again
        self._commands: queue.Queue = queue.Queue()
        self._done: queue.Queue = queue.Queue()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="femto_api", daemon=True)
        self._thread.start()

    def send(self, command: str, tag: str = "") -> None:
        self._commands.put((command, tag))

    def poll(self) -> list[Exchange]:
        """The exchanges finished since the last call, oldest first."""
        finished = []
        while not self._done.empty():
            finished.append(self._done.get())
        return finished

    def close(self) -> None:
        self._closing.set()

    def _finish(self, exchange: Exchange) -> None:
        """Parse the reply, write the exchange to the capture file and hand it to ``poll``."""
        ## NOTE: the reply format of the simple websocket is not documented; anything that is not JSON stays text
        try:
            exchange.value = json.loads(exchange.reply)
        except json.JSONDecodeError:
            exchange.value = None
        if self.capture is not None:
            unchanged = exchange.command != "" and self._last_reply.get(exchange.command) == exchange.reply
            self._last_reply[exchange.command] = exchange.reply
            kept = asdict(exchange) | {
                "reply": "" if unchanged else exchange.reply[:REPLY_KEPT],
                "reply_length": len(exchange.reply),
                "unchanged": unchanged,
                "value": None,
            }
            with open(self.capture, "a", encoding="utf-8") as f:
                f.write(json.dumps(kept) + "\n")
        self._done.put(exchange)

    def _run(self) -> None:
        try:
            ## NOTE: max_size None, a channel read as JSON is larger than the library's 1 MB default
            socket = websockets.sync.client.connect(self.url, max_size=None, open_timeout=5)
        except (OSError, TimeoutError, websockets.exceptions.WebSocketException) as e:
            self.error = f"no connection to {self.url}: {e}. Is MESc open? The manual's other address is {URL}/websocket"
            logger.error(self.error)
            return
        self.connected = True
        try:
            while not self._closing.is_set():
                try:
                    command, tag = self._commands.get(timeout=IDLE_LISTEN_S)
                except queue.Empty:
                    ## NOTE: a subscribed event arrives unasked; whether MESc sends it on this socket is not known yet
                    try:
                        unasked = socket.recv(timeout=0)
                    except TimeoutError:
                        continue
                    self._finish(Exchange(at=datetime.now().isoformat(), command="", reply=str(unasked), tag="unasked"))
                    continue
                exchange = Exchange(at=datetime.now().isoformat(), command=command, tag=tag)
                start = time.perf_counter()
                socket.send(command)
                try:
                    exchange.reply = str(socket.recv(timeout=REPLY_TIMEOUT_S))
                except TimeoutError:
                    exchange.error = f"no reply in {REPLY_TIMEOUT_S:.0f} s"
                    self.error = f"{exchange.error} to {command}; connection closed, press connect"
                    self._finish(exchange)
                    break
                exchange.seconds = time.perf_counter() - start
                self._finish(exchange)
        except websockets.exceptions.WebSocketException as e:
            self.error = f"connection lost: {e}"
            logger.error(self.error)
        finally:
            self.connected = False
            socket.close()
