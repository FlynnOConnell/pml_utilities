"""A camera beside a recording: its video and the per-frame measurements made on it, placed on the pulses that triggered the frames.

A table has a header row and one numeric row per frame (a pupil tracker's
diameter, an eye area). It carries no times of its own: frame ``k`` was
taken at pulse ``k`` of the digital line that triggered the camera, which is
the line holding as many pulses as the table has rows
(``analysis.pulses.counted_line``). A video is placed the same way, by its
frame count.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["CAMERA_FOLDERS", "VIDEO_SUFFIXES", "CameraVideo", "find_camera_files", "read_frame_table"]

# folder names a session keeps its camera files under, matched as prefixes
CAMERA_FOLDERS = ("pupil", "eye", "camera", "video")
VIDEO_SUFFIXES = (".avi", ".mp4", ".mkv", ".mov")


def find_camera_files(recording, suffixes: tuple[str, ...]) -> list[Path]:
    """The files of ``suffixes`` in the camera folders of ``recording``'s folder and the two above it."""
    folder = Path(recording).parent
    return sorted(
        file
        for session in (folder, folder.parent, folder.parent.parent)
        for camera in session.iterdir()
        if camera.is_dir() and camera.name.lower().startswith(CAMERA_FOLDERS)
        for file in camera.iterdir()
        if file.suffix.lower() in suffixes
    )


class CameraVideo:
    """One video file read a frame at a time, as ``(Y, X)`` uint8 grey."""

    def __init__(self, path):
        try:
            import av
        except ImportError as e:
            raise ImportError("a camera video needs PyAV: uv pip install av") from e

        self.path = Path(path)
        self._container = av.open(str(self.path))
        self._stream = self._container.streams.video[0]
        self.n_frames = int(self._stream.frames)
        # one frame in the stream's own time units
        self._step = 1 / (self._stream.average_rate * self._stream.time_base)

    def frame(self, k: int) -> np.ndarray:
        """Frame ``k``, 0-based."""
        pts = (self._stream.start_time or 0) + round(k * self._step)
        self._container.seek(pts, stream=self._stream)
        for frame in self._container.decode(self._stream):
            if frame.pts >= pts:
                return frame.to_ndarray(format="gray")
        raise IndexError(f"{self.path.name} has no frame {k}")

    def close(self) -> None:
        self._container.close()


def read_frame_table(path) -> dict[str, np.ndarray]:
    """``{column: values}`` of a CSV with one header row, one float64 value per frame."""
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    return {name: np.atleast_1d(table[name]) for name in table.dtype.names}
