"""A trace measured from its marked soma: every point's distance along the paths, and where a scan's ROIs sit on that tree.

``mbo stack-annotate`` marks the soma and edits the paths; the dashboard reads the saved trace and
shows each ROI's distance. Both call the two functions here, so the two never disagree.
``ridge_routes`` is the second method: the cheapest route through the ridge-filtered stack, with no trace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import scipy.spatial
import skimage.graph

from mbo_utilities.annotation.neurite_trace import Trace, _path_voxels

MAX_GAP_UM = 5.0  ## an ROI farther than this from the soma's tree is off the cell and gets no distance
RIDGE_QUANTILE = 0.999  ## the ridge is scaled to this quantile before it becomes a cost
RIDGE_EPS = 0.01  ## floor of the scaled ridge: a voxel off every neurite costs 1 / RIDGE_EPS per um


@dataclass
class SomaTree:
    """A trace's distinct points as one graph, measured from the marked soma along the paths."""

    points: np.ndarray  ## (n_points + 1, 3) z, y, x in voxels; the soma is the last
    along_um: np.ndarray  ## (n_points + 1,) distance from the soma along the paths, inf where no path leads to it
    before: np.ndarray  ## (n_points + 1,) the point before each on its route from the soma, negative at the soma and off the cell
    cell: set  ## ids of the paths joined to the soma


def soma_tree(trace: Trace) -> SomaTree | None:
    """
    Measure a trace from its soma: the shortest route along the paths to every point.

    Paths are joined where they share a point (skan's junctions, the ends of an accepted link).
    The soma is one more point, joined straight to every path point within ``trace.soma_radius_um``
    of it. Proposed links are not part of the tree.

    Returns
    -------
    SomaTree | None
        None when the trace has no soma marked.
    """
    if trace.soma is None:
        return None
    voxel_um = np.asarray(trace.voxel_um, np.float64)
    ids = list(trace.paths)
    lengths = np.array([len(trace.paths[i]) for i in ids], np.int64)
    stacked = np.concatenate([np.asarray(trace.paths[i], np.float32).reshape(-1, 3) for i in ids] or [np.zeros((0, 3), np.float32)])
    points, node_of = np.unique(stacked, axis=0, return_inverse=True)
    node_of = node_of.reshape(-1)
    n_points = len(points)
    points = np.vstack([points, np.asarray(trace.soma, np.float32)[None]])  ## (n_points + 1, 3)
    points_um = points * voxel_um
    is_step = np.ones(len(stacked), bool)
    is_step[np.cumsum(lengths) - 1] = False
    first = np.flatnonzero(is_step)
    near = np.flatnonzero(np.linalg.norm(points_um[:n_points] - points_um[n_points], axis=1) <= trace.soma_radius_um)
    edges = np.column_stack(
        [np.concatenate([node_of[first], near]), np.concatenate([node_of[first + 1], np.full(len(near), n_points)])]
    )
    ## NOTE: a sparse matrix sums repeated entries, so each edge goes in once
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    graph = scipy.sparse.coo_matrix(
        (np.linalg.norm(points_um[edges[:, 0]] - points_um[edges[:, 1]], axis=1), (edges[:, 0], edges[:, 1])),
        shape=(n_points + 1, n_points + 1),
    ).tocsr()
    along_um, before = scipy.sparse.csgraph.dijkstra(graph, directed=False, indices=n_points, return_predecessors=True)
    starts = node_of[np.cumsum(lengths) - lengths]
    return SomaTree(
        points=points,
        along_um=along_um,
        before=before,
        cell={i for i, start in zip(ids, starts) if np.isfinite(along_um[start])},
    )


def rois_on_cell(tree: SomaTree, voxel_um: tuple, records: list) -> dict:
    """
    Find the point of the soma's tree nearest each ROI of a scan placed on the stack.

    Parameters
    ----------
    tree : SomaTree
        The trace measured from its soma.
    voxel_um : tuple
        The stack's voxel size (dz, dy, dx).
    records : list
        ``mesc_geometry.image_overlays`` of the scan on the stack. Every pixel along an ROI's outline is tried.

    Returns
    -------
    dict
        ROI index -> (row of ``tree.points``, gap between the ROI and that point in um).
    """
    voxel_um = np.asarray(voxel_um, np.float64)
    on_cell = np.flatnonzero(np.isfinite(tree.along_um))
    nearest = scipy.spatial.cKDTree(tree.points[on_cell] * voxel_um)
    found = {}
    for record in records:
        ## NOTE: image_overlays counts a pixel from its corner and gives (column, row)
        outline = np.asarray(record["pixels"], np.float64)[:, ::-1] - 0.5
        voxels = _path_voxels(np.column_stack([np.full(len(outline), float(record["slice"])), outline]))
        gaps, rows = nearest.query(voxels * voxel_um)
        found[record["roi"]] = (int(on_cell[rows[np.argmin(gaps)]]), float(gaps.min()))
    return found


def along_between(tree: SomaTree, a: int, b: int) -> float:
    """The distance in um between points ``a`` and ``b`` of the tree along its paths: through the last point their routes from the soma share."""
    route = set()
    i = a
    while i >= 0:
        route.add(i)
        i = int(tree.before[i])
    j = b
    while j not in route:
        j = int(tree.before[j])
    return float(tree.along_um[a] + tree.along_um[b] - 2 * tree.along_um[j])


def soma_of_scan(records: list, domains: dict) -> tuple | None:
    """
    Place the soma at the middle of the scan's ROIs whose domain is named soma.

    Parameters
    ----------
    records : list
        ``mesc_geometry.image_overlays`` of the scan on the stack.
    domains : dict
        ROI index -> domain name (``mesc_reference.roi_domains``).

    Returns
    -------
    tuple | None
        (z, y, x) in voxels; None when no such ROI is inside the stack.
    """
    middles = [
        (record["slice"], *(np.asarray(record["pixels"]).mean(axis=0)[::-1] - 0.5))
        for record in records
        if domains.get(record["roi"], "").lower() == "soma"
    ]
    return tuple(float(v) for v in np.mean(middles, axis=0)) if middles else None


def ridge_routes(ridge: np.ndarray, voxel_um: tuple, soma: tuple, records: list) -> dict:
    """
    Route from the soma to each ROI along the cheapest path through the ridge-filtered stack, the way SNT's tracer joins two clicks.

    A voxel costs 1 / (ridge + ``RIDGE_EPS``) per um, the ridge scaled to its ``RIDGE_QUANTILE``. No trace or skeleton
    is needed, so an ROI the skeleton leaves off the cell still gets a distance. The length sums the unsmoothed voxel
    steps, as SNT sums its paths.

    Parameters
    ----------
    ridge : np.ndarray
        ``neurite_tracing.ridge_volume`` of the stack. Shape (Z, Y, X).
    voxel_um : tuple
        The stack's voxel size (dz, dy, dx).
    soma : tuple
        (z, y, x) in voxels: the trace's soma or ``soma_of_scan``.
    records : list
        ``mesc_geometry.image_overlays`` of the scan on the stack. Each ROI's route ends at the middle of its outline.

    Returns
    -------
    dict
        ROI index -> (length in um, route (n_points, 3) z, y, x in voxels).
    """
    voxel_um = np.asarray(voxel_um, np.float64)
    costs = 1.0 / (np.clip(ridge / np.quantile(ridge, RIDGE_QUANTILE), 0.0, 1.0) + RIDGE_EPS)
    last = np.array(costs.shape) - 1
    mcp = skimage.graph.MCP_Geometric(costs, sampling=tuple(voxel_um))
    mcp.find_costs([tuple(int(v) for v in np.clip(np.round(soma), 0, last))])
    found = {}
    for record in records:
        ## NOTE: image_overlays counts a pixel from its corner and gives (column, row)
        middle = (record["slice"], *(np.asarray(record["pixels"], np.float64).mean(axis=0)[::-1] - 0.5))
        route = np.asarray(mcp.traceback(tuple(int(v) for v in np.clip(np.round(middle), 0, last))), np.float64)
        found[record["roi"]] = (float(np.linalg.norm(np.diff(route * voxel_um, axis=0), axis=1).sum()), route)
    return found
