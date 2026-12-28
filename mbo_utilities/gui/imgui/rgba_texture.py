"""An RGBA picture as a texture of wgpu's imgui backend, for windows a rendercanvas draws."""

from __future__ import annotations

import numpy as np
import wgpu


class RgbaTexture:
    """One (height, width, 4) uint8 picture, with the ``texture_id()`` hello_imgui's own textures have."""

    def __init__(self, backend, rgba: np.ndarray):
        height, width = rgba.shape[:2]
        self.shape = rgba.shape
        self._device = backend._device
        self._texture = self._device.create_texture(
            size=(width, height, 1),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.write(rgba)
        self.ref = backend.register_texture(self._texture.create_view())

    def write(self, rgba: np.ndarray) -> None:
        """Replace the picture with another of its shape."""
        height, width = self.shape[:2]
        self._device.queue.write_texture(
            {"texture": self._texture, "mip_level": 0, "origin": (0, 0, 0)},
            np.ascontiguousarray(rgba).tobytes(),
            {"offset": 0, "bytes_per_row": width * 4, "rows_per_image": height},
            (width, height, 1),
        )

    def texture_id(self) -> int:
        return self.ref.get_tex_id()
