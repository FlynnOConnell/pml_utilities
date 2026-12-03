"""A MESc scan's lines or patches drawn over the stack's four views, where ``analysis.mesc_placement`` put them.

Each ROI is one line per view, from its ``mesc_geometry.image_overlays`` record: its outline on XY while
its slice is on screen, the part of it that XZ and YZ cut through, at its depth, and its outline at its
depth in 3D.
"""

from dataclasses import dataclass, field

import numpy as np

from mbo_utilities.gui.mesc_reference import overlay_rgb
from mbo_utilities.gui.stack_trace_layer import draw_over_volume

THICKNESS = 3.0
HEIGHT = 2.7  ## above the trace (stack_trace_layer.HEIGHT_XY), below the brush preview
CUT_REACH_PX = 2.0  ## an outline point this close to the cut of XZ or YZ is in it; a crossing is drawn twice as long
VIEWS = ("xy", "xz", "yz", "3d")


@dataclass
class ScanLayer:
    """One scan's ROIs on a stack and their lines in each view."""

    records: list  ## mesc_geometry.image_overlays of the scan on the stack: one dict per ROI inside it
    subplots: dict  ## view -> Subplot
    z_scale: float
    outlines: list = field(default_factory=list)  ## per ROI, (n, 2) [col, row] in image pixels, a point per pixel
    lines: dict = field(default_factory=dict)  ## view -> LineCollection, one line per ROI
    visible: bool = True


def resample(points: np.ndarray) -> np.ndarray:
    """A polyline with a point per pixel of its length. Shape (n, 2) in, (m, 2) out."""
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    at = np.linspace(0.0, along[-1], int(np.ceil(along[-1])) + 1)
    return np.column_stack([np.interp(at, along, points[:, k]) for k in (0, 1)])


def view_points(outline: np.ndarray, plane: int, view: str, z_scale: float) -> np.ndarray:
    """
    One ROI's line in one view, in that view's world coordinates.

    Parameters
    ----------
    outline : np.ndarray
        ``[col, row]`` in image pixels. Shape (n, 2).
    plane : int
        The slice the ROI sits on.
    view : str
        ``"xy"`` and ``"3d"`` take the whole outline; ``"xz"`` and ``"yz"`` its extent as two points at its depth.
    z_scale : float
        Plane spacing in pixels.

    Returns
    -------
    np.ndarray
        ``(x, y, z)``. Shape (n, 3) or (2, 3) float32.
    """
    columns, rows = outline[:, 0], outline[:, 1]
    if view == "xy":
        points = [columns, rows, np.full(len(outline), HEIGHT)]
    elif view == "3d":
        points = [columns, rows, np.full(len(outline), plane * z_scale)]
    else:
        depth = np.full(2, plane * z_scale)
        span = (columns.min(), columns.max()) if view == "xz" else (rows.min(), rows.max())
        points = [span, depth, np.full(2, HEIGHT)] if view == "xz" else [depth, span, np.full(2, HEIGHT)]
    return np.column_stack(points).astype(np.float32)


def build_layer(records: list, subplots: dict, z_scale: float) -> ScanLayer:
    """
    Draw a scan's ROIs.

    Parameters
    ----------
    records : list
        ``mesc_geometry.image_overlays`` of the scan on the stack, at its placement's shift.
    subplots : dict
        ``"xy"``, ``"xz"``, ``"yz"`` and ``"3d"`` subplots.
    z_scale : float
        Plane spacing in pixels.

    Returns
    -------
    ScanLayer
        The layer, with its graphics added.
    """
    layer = ScanLayer(records=records, subplots=subplots, z_scale=z_scale)
    ## NOTE: image_overlays counts a pixel from its corner, fastplotlib from its centre
    layer.outlines = [resample(points=record["pixels"] - 0.5) for record in records]
    for view in VIEWS:
        layer.lines[view] = subplots[view].add_line_collection(
            [
                view_points(outline=outline, plane=record["slice"], view=view, z_scale=z_scale)
                for outline, record in zip(layer.outlines, records)
            ],
            colors=[overlay_rgb(record) for record in records],
            thickness=THICKNESS,
            name="scan",
        )
    for line in layer.lines["3d"].graphics:
        draw_over_volume(graphic=line)
    return layer


def show_position(layer: ScanLayer, z: int, y: int, x: int) -> None:
    """Show each ROI where the views cut it: on XY while its slice is on screen, on XZ and YZ the part within reach of the cut."""
    planes = np.array([record["slice"] for record in layer.records])
    layer.lines["xy"].visibles = (planes == z) & layer.visible
    layer.lines["3d"].visibles = np.full(len(planes), layer.visible)
    for view, axis, cut in (("xz", 1, y), ("yz", 0, x)):
        visibles = np.zeros(len(planes), bool)
        for index, outline in enumerate(layer.outlines):
            near = outline[np.abs(outline[:, axis] - cut) <= CUT_REACH_PX, 1 - axis]
            if len(near):
                middle, half = (near.min() + near.max()) / 2, max((near.max() - near.min()) / 2, CUT_REACH_PX)
                layer.lines[view].graphics[index].data[:, 1 - axis] = (middle - half, middle + half)
                visibles[index] = layer.visible
        layer.lines[view].visibles = visibles


def roi_position(layer: ScanLayer, index: int) -> tuple:
    """``(z, y, x)`` voxel at the middle of ROI ``index``."""
    column, row = layer.outlines[index].mean(axis=0)
    return layer.records[index]["slice"], int(round(row)), int(round(column))
