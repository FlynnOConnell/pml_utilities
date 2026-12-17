"""
output metadata computation for subsetted data.

handles automatic adjustment of metadata when writing subsets:
- all dimensions are reactive (Lx, Ly, num_zplanes, num_timepoints)
- z-step size scales with plane step
- frame rate validity depends on contiguity
- format-specific builders for ImageJ, OME, napari
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mbo_utilities.metadata.base import AXIS_KEYS, METADATA_PARAMS, VoxelSize
from mbo_utilities.metadata.io import OME_LAYOUT_KEYS
from mbo_utilities.metadata.params import get_param

# lowercase spellings of every registered rate key, used to keep all rate
# aliases present in a source dict consistent with the recomputed rate
_FS_ALIASES_LOWER = frozenset(a.lower() for a in ("fs", *METADATA_PARAMS["fs"].aliases))
_FINTERVAL_ALIASES_LOWER = frozenset(
    a.lower() for a in ("finterval", *METADATA_PARAMS["finterval"].aliases)
)


def select_axis_values(
    md: dict, sizes: dict[str, int], selections: dict[str, list[int]]
) -> dict:
    """``md`` with every per-index list (``AXIS_KEYS``) cut to the 0-based
    ``selections``; a list whose length is not its axis's size is left alone.
    """
    out = dict(md)
    for dim, selected in selections.items():
        for key in AXIS_KEYS.get(dim, ()):
            values = out.get(key)
            if isinstance(values, (list, tuple)) and len(values) == sizes.get(dim):
                out[key] = [values[i] for i in selected]
    return out


@dataclass
class OutputMetadata:
    """
    computes adjusted metadata for output based on selection.

    handles the transformation of source metadata to output metadata
    when subsets of data are being written (e.g., every Nth z-plane,
    specific frame ranges, spatial cropping, etc.)

    Parameters
    ----------
    source : dict
        source metadata dictionary
    source_shape : tuple[int, ...]
        shape of the source array
    source_dims : tuple[str, ...] | None
        dimension labels for source array (e.g., ("T", "Z", "Y", "X"))
    selections : dict[str, list[int]] | None
        mapping of dim name -> 0-based indices selected
        e.g., {"T": [0,1,2], "Z": [0,2,4], "Y": range(100,400), "X": range(50,450)}

    Examples
    --------
    >>> meta = {"dz": 5.0, "fs": 30.0, "dx": 0.5, "dy": 0.5}
    >>> out = OutputMetadata(meta, (100, 28, 512, 512), ("T", "Z", "Y", "X"),
    ...                      selections={"Z": [0, 2, 4, 6]})
    >>> out.dz  # every 2nd plane -> dz doubles
    10.0
    >>> out.num_zplanes
    4
    >>> out.Ly  # unchanged (no Y selection)
    512
    """

    source: dict
    source_shape: tuple[int, ...] = field(default_factory=tuple)
    source_dims: tuple[str, ...] | None = None
    selections: dict[str, list[int]] | None = None

    frame_indices: list[int] | None = None
    plane_indices: list[int] | None = None
    source_num_frames: int | None = None
    source_num_planes: int | None = None

    _is_contiguous: bool = field(default=True, init=False)
    _frame_step: int = field(default=1, init=False)
    _z_step_factor: int = field(default=1, init=False)
    _z_uniform: bool = field(default=True, init=False)
    _output_shape: tuple[int, ...] = field(default_factory=tuple, init=False)

    def __post_init__(self):
        """Compute derived values after init."""
        if self.selections is None:
            self.selections = {}

        if self.frame_indices is not None and "T" not in self.selections:
            self.selections["T"] = list(self.frame_indices)
        if self.plane_indices is not None and "Z" not in self.selections:
            self.selections["Z"] = list(self.plane_indices)

        if self.source_dims is None:
            self.source_dims = ("T", "C", "Z", "Y", "X")

        self._compute_contiguity()
        self._compute_z_step_factor()
        self._compute_output_shape()

    def _compute_contiguity(self):
        """Determine if frame selection is contiguous with uniform step."""
        t_sel = self.selections.get("T") if self.selections else None
        if t_sel is None:
            t_sel = self.frame_indices

        if t_sel is None or len(t_sel) <= 1:
            self._is_contiguous = True
            self._frame_step = 1
            return

        steps = [t_sel[i + 1] - t_sel[i] for i in range(len(t_sel) - 1)]

        if not steps:
            self._is_contiguous = True
            self._frame_step = 1
            return

        unique_steps = set(steps)
        if len(unique_steps) == 1:
            self._frame_step = abs(steps[0])
            self._is_contiguous = True
        else:
            self._is_contiguous = False
            self._frame_step = 1

    def _compute_z_step_factor(self):
        """Compute z-step multiplication factor from plane selection."""
        z_sel = self.selections.get("Z") if self.selections else None
        if z_sel is None:
            z_sel = self.plane_indices

        if z_sel is None or len(z_sel) <= 1:
            self._z_step_factor = 1
            return

        steps = [z_sel[i + 1] - z_sel[i] for i in range(len(z_sel) - 1)]

        if not steps:
            self._z_step_factor = 1
            return

        # planes 1, 7, 14 have no one spacing, so dz is left unset like fs for a gapped T
        self._z_step_factor = abs(steps[0])
        self._z_uniform = len(set(steps)) == 1

    def _compute_output_shape(self):
        """Compute output shape based on selections."""
        if not self.source_shape or not self.source_dims:
            self._output_shape = self.source_shape
            return

        output = []
        for i, dim in enumerate(self.source_dims):
            dim_upper = dim.upper()
            if self.selections and dim_upper in self.selections:
                output.append(len(self.selections[dim_upper]))
            elif i < len(self.source_shape):
                output.append(self.source_shape[i])
            else:
                output.append(1)
        self._output_shape = tuple(output)

    def _get_step_factor(self, dim: str) -> int:
        """Get step factor for a dimension (1 if not uniformly spaced)."""
        sel = self.selections.get(dim.upper()) if self.selections else None
        if sel is None or len(sel) <= 1:
            return 1

        steps = [sel[i + 1] - sel[i] for i in range(len(sel) - 1)]
        unique_steps = set(steps)
        if len(unique_steps) == 1:
            return abs(steps[0])
        return 1

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Shape of output array after selections."""
        return self._output_shape

    @property
    def Lx(self) -> int:
        """Output width (X dimension size)."""
        if not self.source_dims:
            return self.source_shape[-1] if self.source_shape else 0
        try:
            idx = list(self.source_dims).index("X")
            return self._output_shape[idx] if idx < len(self._output_shape) else 0
        except ValueError:
            return self.source_shape[-1] if self.source_shape else 0

    @property
    def Ly(self) -> int:
        """Output height (Y dimension size)."""
        if not self.source_dims:
            return self.source_shape[-2] if len(self.source_shape) >= 2 else 0
        try:
            idx = list(self.source_dims).index("Y")
            return self._output_shape[idx] if idx < len(self._output_shape) else 0
        except ValueError:
            return self.source_shape[-2] if len(self.source_shape) >= 2 else 0

    @property
    def num_timepoints(self) -> int:
        """Number of timepoints in output."""
        if not self.source_dims:
            return self.num_frames or 1
        try:
            idx = list(self.source_dims).index("T")
            return self._output_shape[idx] if idx < len(self._output_shape) else 1
        except ValueError:
            return 1

    @property
    def num_zplanes(self) -> int:
        """Number of z-planes in output."""
        if not self.source_dims:
            return self.num_planes or 1
        try:
            idx = list(self.source_dims).index("Z")
            return self._output_shape[idx] if idx < len(self._output_shape) else 1
        except ValueError:
            return 1

    @property
    def num_color_channels(self) -> int:
        """Number of color channels in output."""
        if not self.source_dims:
            return get_param(self.source, "num_color_channels", default=1) or 1
        try:
            idx = list(self.source_dims).index("C")
            return self._output_shape[idx] if idx < len(self._output_shape) else 1
        except ValueError:
            return get_param(self.source, "num_color_channels", default=1) or 1

    @property
    def is_contiguous(self) -> bool:
        """Whether frame selection is contiguous with uniform step."""
        return self._is_contiguous

    @property
    def z_step_factor(self) -> int:
        """Multiplication factor for z-step (step between selected planes)."""
        return self._z_step_factor

    @property
    def num_frames(self) -> int | None:
        """Number of frames in output (legacy, use num_timepoints)."""
        t_sel = self.selections.get("T") if self.selections else None
        if t_sel is None:
            t_sel = self.frame_indices
        if t_sel is not None:
            return len(t_sel)
        return self.source_num_frames

    @property
    def num_planes(self) -> int | None:
        """Number of planes in output (legacy, use num_zplanes)."""
        z_sel = self.selections.get("Z") if self.selections else None
        if z_sel is None:
            z_sel = self.plane_indices
        if z_sel is not None:
            return len(z_sel)
        return self.source_num_planes

    # dz and fs carry `_metadata_provenance` so a second pass over already-scaled
    # metadata does not scale it twice: dz = base * stride, fs = base / stride
    def _provenance(self) -> dict:
        """Current provenance dict from source (empty when absent)."""
        prov = self.source.get("_metadata_provenance")
        return dict(prov) if isinstance(prov, dict) else {}

    def _field_base_and_prior_stride(self, field_name: str) -> tuple[Any, int]:
        """(base, cumulative_stride_applied_before_this_call) for a field.

        The provenance record counts only while it still describes the current
        value (base * stride for dz, base / stride for fs); a value changed
        since (frame binning, a metadata edit) becomes the new base with prior
        stride 1, as does a source with no record.
        """
        current = get_param(self.source, field_name)
        prov = self._provenance().get(field_name) or {}
        if "base" in prov and current is not None:
            base, stride = float(prov["base"]), int(prov.get("stride", 1))
            implied = base * stride if field_name == "dz" else base / stride
            if abs(implied - float(current)) <= 1e-6 * abs(float(current)):
                return base, stride
        return current, 1

    @property
    def dz(self) -> float | None:
        """Adjusted z-step for output planes."""
        base, prior = self._field_base_and_prior_stride("dz")
        if base is None or not self._z_uniform:
            return None
        return float(base) * prior * self._z_step_factor

    @property
    def dx(self) -> float:
        """Pixel size in x (adjusted if X selection has step > 1)."""
        source_dx = get_param(self.source, "dx", default=1.0) or 1.0
        x_step = self._get_step_factor("X")
        return source_dx * x_step

    @property
    def dy(self) -> float:
        """Pixel size in y (adjusted if Y selection has step > 1)."""
        source_dy = get_param(self.source, "dy", default=1.0) or 1.0
        y_step = self._get_step_factor("Y")
        return source_dy * y_step

    @property
    def voxel_size(self) -> VoxelSize:
        """Adjusted voxel size for output."""
        return VoxelSize(dx=self.dx, dy=self.dy, dz=self.dz)

    @property
    def fs(self) -> float | None:
        """Frame rate - only valid for contiguous frames."""
        if not self._is_contiguous:
            return None
        base, prior = self._field_base_and_prior_stride("fs")
        if base is None:
            return None
        denom = prior * self._frame_step
        if denom <= 0:
            return None
        return float(base) / denom

    def _build_provenance_stamp(self) -> dict:
        """Return the provenance dict to emit on the output, accumulating
        this pass's stride into the existing record.
        """
        prov = self._provenance()
        dz_base, dz_prior = self._field_base_and_prior_stride("dz")
        fs_base, fs_prior = self._field_base_and_prior_stride("fs")
        if dz_base is not None and self._z_uniform:
            prov["dz"] = {
                "base": float(dz_base),
                "stride": int(dz_prior * self._z_step_factor),
            }
        if fs_base is not None and self._is_contiguous:
            prov["fs"] = {
                "base": float(fs_base),
                "stride": int(fs_prior * self._frame_step),
            }
        else:
            prov.pop("fs", None)
        return prov

    @property
    def finterval(self) -> float | None:
        """Frame interval in seconds (1/fs)."""
        fs = self.fs
        if fs is None or fs <= 0:
            return None
        return 1.0 / fs

    def to_imagej(self, shape: tuple) -> tuple[dict, tuple]:
        """
        Build ImageJ-compatible metadata dict and resolution tuple.

        Parameters
        ----------
        shape : tuple
            output array shape, always 5D TZCYX

        Returns
        -------
        tuple[dict, tuple]
            (imagej_metadata, resolution) ready for tifffile
        """
        vs = self.voxel_size

        ij_meta = {
            "unit": "um",
            "loop": False,
        }

        n_frames = shape[0]
        n_slices = shape[1]
        n_channels = shape[2]
        ij_meta["images"] = n_frames * n_slices * n_channels
        ij_meta["frames"] = n_frames
        ij_meta["slices"] = n_slices
        ij_meta["channels"] = n_channels
        ij_meta["hyperstack"] = True

        if vs.dz is not None:
            ij_meta["spacing"] = vs.dz

        if self._is_contiguous and self.finterval is not None:
            ij_meta["finterval"] = self.finterval

        res_x = 1.0 / vs.dx if vs.dx and vs.dx > 0 else 1.0
        res_y = 1.0 / vs.dy if vs.dy and vs.dy > 0 else 1.0

        return ij_meta, (res_x, res_y)

    def to_ome_ngff(self, dims: tuple[str, ...] = ("T", "Z", "Y", "X")) -> dict:
        """
        Build OME-NGFF v0.5 compliant metadata.

        Parameters
        ----------
        dims : tuple[str, ...]
            dimension labels for the output array

        Returns
        -------
        dict
            OME-NGFF v0.5 multiscales metadata
        """
        from mbo_utilities.arrays.features._dim_tags import (
            dims_to_ome_axes,
            normalize_dims,
        )

        vs = self.voxel_size
        dims = normalize_dims(dims)
        axes = dims_to_ome_axes(dims)

        scales = []
        for dim in dims:
            if dim == "T":
                if self._is_contiguous and self.finterval is not None:
                    scales.append(self.finterval)
                else:
                    scales.append(1.0)
            elif dim == "Z":
                scales.append(vs.dz if vs.dz is not None else 1.0)
            elif dim == "Y":
                scales.append(vs.dy)
            elif dim == "X":
                scales.append(vs.dx)
            else:
                scales.append(1.0)

        return {
            "axes": axes,
            "coordinateTransformations": [{"type": "scale", "scale": scales}],
        }

    def to_napari_scale(self, dims: tuple[str, ...] = ("T", "Z", "Y", "X")) -> tuple:
        """Build napari-compatible scale tuple."""
        vs = self.voxel_size
        scale = []

        for dim in dims:
            dim_upper = dim.upper()
            if dim_upper == "T":
                if self._is_contiguous and self.finterval is not None:
                    scale.append(self.finterval)
                else:
                    scale.append(1.0)
            elif dim_upper == "Z":
                scale.append(vs.dz if vs.dz is not None else 1.0)
            elif dim_upper == "Y":
                scale.append(vs.dy)
            elif dim_upper == "X":
                scale.append(vs.dx)
            elif dim_upper == "C":
                scale.append(1.0)

        return tuple(scale)

    def to_dict(self, include_aliases: bool = True) -> dict:
        """
        Export as flat metadata dict with all reactive values.

        all dimension sizes and scales are adjusted based on selections.

        Parameters
        ----------
        include_aliases : bool
            if True, includes all standard aliases (OME, ImageJ, legacy)

        Returns
        -------
        dict
            metadata dictionary with adjusted values
        """
        result = {k: v for k, v in self.source.items() if k not in OME_LAYOUT_KEYS}

        result["shape"] = self.output_shape

        # fill spatial dimensions only when the source doesn't already
        # carry them. upstream writers (e.g. axial-shift bin writes)
        # pre-compute padded Ly/Lx and put them in the source dict
        # before calling us — clobbering those with the raw output_shape
        # derivation was corrupting ops.npy, making suite2p miscount
        # frames in the padded binary.
        result.setdefault("Lx", self.Lx)
        result.setdefault("Ly", self.Ly)

        vs = self.voxel_size
        result.update(vs.to_dict(include_aliases=include_aliases))

        # stamp provenance for stride-aware fields so later reads of this
        # metadata don't treat our scaled `dz`/`fs` as if they were raw.
        prov_stamp = self._build_provenance_stamp()
        if prov_stamp:
            result["_metadata_provenance"] = prov_stamp

        # NOTE: every rate alias the source carried is repaired or nulled with the canonicals; a decimated write would otherwise leave `framerate` at the source rate while `fs` changed
        fs = self.fs
        finterval = self.finterval
        rate_adjusted = False
        if self._is_contiguous:
            if fs is not None:
                result["fs"] = fs
                result["frame_rate"] = fs
                rate_adjusted = True
            if finterval is not None:
                result["finterval"] = finterval
            for key in list(result):
                if not isinstance(key, str):
                    continue
                low = key.lower()
                if low in _FS_ALIASES_LOWER and fs is not None:
                    result[key] = fs
                elif low in _FINTERVAL_ALIASES_LOWER and finterval is not None:
                    result[key] = finterval
            result["is_contiguous"] = True
        else:
            result["is_contiguous"] = False
            result["fs"] = None
            result["frame_rate"] = None
            result["finterval"] = None
            rate_adjusted = True
            for key in list(result):
                if not isinstance(key, str):
                    continue
                low = key.lower()
                if low in _FS_ALIASES_LOWER or low in _FINTERVAL_ALIASES_LOWER:
                    result[key] = None
            source_fs = get_param(self.source, "fs")
            if source_fs is not None:
                result["source_fs"] = source_fs

        if rate_adjusted:
            # a recomputed (or nulled) rate invalidates any OME block carried
            # from the source: its time scale still describes the pre-selection
            # rate, and writers regenerate a fresh OME block from this dict —
            # a stale carried copy would shadow it and warn on every access.
            for key in ("ome", "multiscales", "_ome_time_scale"):
                result.pop(key, None)

        # suite2p and older readers look these spellings up by name; any other alias the source carried is refreshed too
        stamped = {
            "num_timepoints": ("nframes", "num_frames", "n_frames", "timepoints", "T", "nt"),
            "num_zplanes": ("nplanes", "num_planes", "n_planes", "zplanes", "Z", "nz", "slices"),
        }
        for canonical, value in (("num_timepoints", self.num_timepoints), ("num_zplanes", self.num_zplanes)):
            result[canonical] = value
            for alias in METADATA_PARAMS[canonical].aliases:
                if alias in stamped[canonical] or alias in result:
                    result[alias] = value
        result["num_color_channels"] = self.num_color_channels

        result = select_axis_values(
            result,
            dict(zip(self.source_dims, self.source_shape, strict=False)),
            self.selections,
        )

        if self._z_step_factor > 1:
            result["z_step_factor"] = self._z_step_factor
        if self._frame_step > 1:
            result["frame_step"] = self._frame_step

        return result

    def __repr__(self) -> str:
        parts = ["OutputMetadata("]
        parts.append(f"shape={self.output_shape}")
        if self.dz is not None:
            parts.append(f", dz={self.dz:.2f}um")
            if self._z_step_factor > 1:
                parts.append(f" (x{self._z_step_factor})")
        if self.fs is not None:
            parts.append(f", fs={self.fs:.2f}Hz")
        elif not self._is_contiguous:
            parts.append(", fs=N/A (non-contiguous)")
        parts.append(")")
        return "".join(parts)
