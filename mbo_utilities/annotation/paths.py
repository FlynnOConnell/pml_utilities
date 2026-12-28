"""Where a recording's ROI work is saved: its folder and its rois zarr."""

from __future__ import annotations

import hashlib
from pathlib import Path

from mbo_utilities.arrays.features._dim_tags import TAG_REGISTRY, DimensionTag, OutputFilename

__all__ = [
    "PROCESSED_SUFFIX",
    "ROIS_SUFFIX",
    "data_folder",
    "folder_beside",
    "labels_path",
    "roi_folder",
    "saved_file",
    "slice_name",
    "unit_tag",
]

ROIS_SUFFIX = ".rois.zarr"
PROCESSED_SUFFIX = "_processed"


def unit_tag(key) -> str:
    """A recording's key in a file holding several, as it is spelled in file and folder names: ``MSession_0_MUnit_3``; ``""`` for None."""
    return str(key or "").strip("/").replace("/", "_")


def data_folder(fpath) -> Path:
    """The folder ``fpath`` is in: a file's parent, a directory itself."""
    base = Path.cwd() if fpath is None else Path(fpath)
    return base.parent if base.suffix else base


def folder_beside(fpath) -> Path:
    """The folder ``fpath``'s work goes to when no other is picked: ``<stem>_processed`` beside a file, a directory itself."""
    base = Path.cwd() if fpath is None else Path(fpath)
    return base.parent / f"{base.stem}{PROCESSED_SUFFIX}" if base.suffix else base


def roi_folder(fpath, root=None, tag: str = "") -> Path:
    """The one folder everything made from ``fpath`` is written to.

    ``<stem>_processed`` beside a file, a directory itself, or
    ``<root>/<name>_<hash of the full path>`` under the folder the user picked
    (``root``, else the ``roi_folder`` preference) so two ``data_raw.bin`` never
    meet. ``tag`` names one recording of a file holding several (a MESc unit's
    ``MSession_0_MUnit_3``), whose outputs get a folder of their own inside it;
    what covers the whole file sits at the top.
    """
    from mbo_utilities.preferences import get_roi_folder

    base = Path.cwd() if fpath is None else Path(fpath)
    root = root or get_roi_folder()
    if root:
        digest = hashlib.sha1(str(base.resolve()).encode()).hexdigest()[:8]
        folder = Path(root) / f"{base.name}_{digest}"
    else:
        folder = folder_beside(fpath)
    return folder / tag if tag else folder


def saved_file(file, fpath, root=None) -> Path | None:
    """``file`` (a path in ``fpath``'s ``roi_folder``) where it exists: there, else in the folder beside the data when another is picked, else where it was written before a recording had a folder of its own (flat in the picked folder, beside the data); None when nowhere."""
    file, folder = Path(file), roi_folder(fpath, root)
    beside = folder_beside(fpath) / (file.relative_to(folder) if file.is_relative_to(folder) else file.name)
    for found in (file, beside, folder / file.name, data_folder(fpath) / file.name):
        if found.exists():
            return found
    return None


def labels_path(fpath, tag: str = "", root=None, suffix: str = "") -> Path:
    """``fpath``'s rois zarr in its ``roi_folder``: ``<stem>.rois.zarr``, or ``<stem>_<tag>.rois.zarr`` in the folder of one recording of a file holding several; ``suffix`` follows the tag in the name."""
    base = Path(fpath)
    stem = base.stem if base.suffix else base.name
    name = "_".join(part for part in (stem, tag, suffix) if part)
    return roi_folder(fpath, root, tag) / f"{name}{ROIS_SUFFIX}"


def slice_name(z: int | None = None, c: int | None = None) -> str:
    """One slice's name in the filename vocabulary (``ch02_zplane03``): the
    C tag before the Z tag, 1-based, only the axes given.
    """
    tags = []
    if c is not None:
        tags.append(DimensionTag(TAG_REGISTRY["C"], int(c) + 1, None))
    if z is not None:
        tags.append(DimensionTag(TAG_REGISTRY["Z"], int(z) + 1, None))
    return OutputFilename(tags).build("")
