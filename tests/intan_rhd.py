"""Writes small genuine Intan RHD2000 files for tests: the header of the traditional one-file-per-interval format, then its data blocks.

Port A holds the amplifier channels, one amplifier channel switched off, and the auxiliary inputs and supply voltage the
software records with every headstage; port B is switched off; the board ADC and digital inputs follow.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

MAGIC = 0xC6912702
AMPLIFIER, AUX, SUPPLY, ADC, DIGITAL_IN = 0, 1, 2, 3, 4


def _qstring(text: str | None) -> bytes:
    if text is None:
        return struct.pack("<I", 0xFFFFFFFF)
    raw = text.encode("utf-16-le")
    return struct.pack("<I", len(raw)) + raw


def _channel(native: str, custom: str, order: int, kind: int, on: bool = True) -> bytes:
    return (
        _qstring(native)
        + _qstring(custom)
        + struct.pack("<hhhhhh", order, order, kind, int(on), order, 0)
        + struct.pack("<hhhh", 0, 0, 0, 0)
        + struct.pack("<ff", 1.5e6, -30.0)
    )


def _group(name: str, prefix: str, channels: list[bytes], on: bool = True) -> bytes:
    head = _qstring(name) + _qstring(prefix) + struct.pack("<hhh", int(on), len(channels), 0)
    return head + b"".join(channels)


def write_rhd(
    path: Path,
    amplifier: np.ndarray,
    digital: np.ndarray | None = None,
    adc: np.ndarray | None = None,
    fs: float = 20000.0,
    version: tuple[int, int] = (3, 3),
    first: int = 0,
    names: list[str] | None = None,
    digital_bits: tuple[int, ...] = (0, 1),
    board_mode: int = 0,
    n_aux: int = 3,
) -> None:
    """Write one ``.rhd`` file.

    ``amplifier`` is ``(channels, samples)`` uint16 counts, ``adc`` the same
    for the board ADC, ``digital`` the ``(samples,)`` uint16 word of the
    digital inputs. ``samples`` is a whole number of blocks (128 from format
    2.0, 60 before); the timestamps start at ``first``.
    """
    n = 128 if version[0] > 1 else 60
    n_amp, n_samples = amplifier.shape
    assert n_samples % n == 0, f"{n_samples} samples is not a whole number of {n}-sample blocks"
    n_blocks = n_samples // n
    names = names or [f"A-{i:03d}" for i in range(n_amp)]

    port_a = [_channel(f"A-{i:03d}", names[i], i, AMPLIFIER) for i in range(n_amp)]
    port_a.append(_channel("A-031", "A-031", 31, AMPLIFIER, on=False))
    port_a += [_channel(f"A-AUX{i + 1}", f"A-AUX{i + 1}", i, AUX) for i in range(n_aux)]
    port_a.append(_channel("A-VDD1", "A-VDD1", 0, SUPPLY))
    groups = [_group("Port A", "A", port_a), _group("Port B", "B", [], on=False)]
    if adc is not None:
        groups.append(
            _group("Board ADC Inputs", "ADC", [_channel(f"ANALOG-IN-{i}", f"ANALOG-IN-{i}", i, ADC) for i in range(len(adc))])
        )
    if digital is not None:
        groups.append(
            _group(
                "Board Digital Inputs",
                "DIN",
                [_channel(f"DIGITAL-IN-{bit:02d}", f"DIGITAL-IN-{bit:02d}", bit, DIGITAL_IN) for bit in digital_bits],
            )
        )

    block = [("t", "<i4" if version >= (1, 2) else "<u4", n), ("amplifier", "<u2", (n_amp, n))]
    if n_aux:
        block.append(("aux", "<u2", (n_aux, n // 4)))
    block.append(("supply", "<u2", 1))
    if adc is not None:
        block.append(("adc", "<u2", (len(adc), n)))
    if digital is not None:
        block.append(("digital_in", "<u2", n))
    blocks = np.zeros(n_blocks, dtype=np.dtype(block))
    blocks["t"] = first + np.arange(n_samples).reshape(n_blocks, n)
    blocks["amplifier"] = amplifier.reshape(n_amp, n_blocks, n).transpose(1, 0, 2)
    blocks["supply"] = 44000
    if adc is not None:
        blocks["adc"] = adc.reshape(len(adc), n_blocks, n).transpose(1, 0, 2)
    if digital is not None:
        blocks["digital_in"] = digital.reshape(n_blocks, n)

    with Path(path).open("wb") as f:
        f.write(struct.pack("<Ihh", MAGIC, *version))
        f.write(struct.pack("<f", fs))
        f.write(struct.pack("<hffffff", 1, 1.0, 0.1, 7500.0, 1.0, 0.1, 7500.0))
        f.write(struct.pack("<h", 2))
        f.write(struct.pack("<ff", 1000.0, 1000.0))
        f.write(_qstring("first note") + _qstring("") + _qstring(None))
        if version >= (1, 1):
            f.write(struct.pack("<h", 0))
        if version >= (1, 3):
            f.write(struct.pack("<h", board_mode))
        if version[0] > 1:
            f.write(_qstring("n/a"))
        f.write(struct.pack("<h", len(groups)))
        f.write(b"".join(groups))
        f.write(blocks.tobytes())
