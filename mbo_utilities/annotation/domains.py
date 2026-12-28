"""A recording file's domain tables, block starts and scan labels in one file.

A file's scans fall into layouts: scans whose ROI numbers mean the same lines,
which share one domain table (the archive's ``scanIDs_ROIs.pkl`` holds one per
experiment). Stored line positions cannot tell layouts apart (stan110_expt1's
lines move up to 7.6 um between scans that share a table), so a layout lists its
scans. Block starts (``first_env``) and labels are per scan and sit at the top,
with the trim: the seconds every reader leaves off the start of a scan
(``trim_s`` for the file, ``scan_trim`` for a scan with its own), and the role
the dashboard gives each of a scan's rows (``roles``: spine or shaft), the shaft
picked for a spine (``pairs``) and the events taken out by hand (``rejected``).

The file is ``<stem>.domains.json`` in the recording's ROI folder
(:func:`~mbo_utilities.annotation.paths.roi_folder`), beside the data unless the
user picked a root; a ``domains.json`` beside the data, the earlier one-table
form, still reads as one layout. The vnoiser tab writes it, ``mbo vnoiser``,
the dashboard and the curation window read it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mbo_utilities.analysis.roi_traces import Domain, domains_from_json
from mbo_utilities.annotation.paths import roi_folder, saved_file

__all__ = [
    "DOMAINS_SUFFIX",
    "LEGACY_FILE",
    "DomainFile",
    "Layout",
    "domain_means",
    "domains_path",
    "drawn_domain_name",
    "find_domains",
    "line_label",
    "scan_of",
    "trim_frames",
    "trim_seconds",
    "trimmed_window",
    "write_membership",
    "write_pair",
    "write_rejected",
    "write_role",
    "write_roi_name",
    "write_trim",
]

DOMAINS_SUFFIX = ".domains.json"
LEGACY_FILE = "domains.json"


@dataclass
class Layout:
    """One domain table and the scans (MUnit numbers) it applies to; no scans
    means every scan no other layout lists. ``run`` names the domains a run
    takes (None: all).
    """

    scans: list[str]
    domains: dict
    run: list[str] | None = None

    def __post_init__(self):
        self.scans = [str(s) for s in self.scans]
        self.domains = {d.name: d.to_json() for d in domains_from_json(self.domains)}
        if not self.domains:
            raise ValueError("a layout defines no domains")
        if self.run is not None:
            self.run = [str(n) for n in self.run]

    def to_json(self) -> dict:
        out = {"scans": list(self.scans), "domains": dict(self.domains)}
        if self.run is not None:
            out["run"] = list(self.run)
        return out


@dataclass
class DomainFile:
    """Every layout of a recording file, its block starts in order, the
    experiment's label list (None when never set), what changed at each
    block start, the seconds left off the start of every scan
    (``trim_s``) or of one (``scan_trim``), and each scan's row roles
    (``roles``: scan -> row -> spine or shaft), the shaft picked for a spine
    (``pairs``: scan -> spine row -> shaft row) and the recording frames of
    the events taken out by hand (``rejected``: scan -> row -> frames).
    """

    layouts: list[Layout] = field(default_factory=list)
    first_env: list[str] = field(default_factory=list)
    labels: list[str] | None = None
    scan_labels: dict[str, list[str]] = field(default_factory=dict)
    trim_s: float = 0.0
    scan_trim: dict[str, float] = field(default_factory=dict)
    roles: dict[str, dict[str, str]] = field(default_factory=dict)
    pairs: dict[str, dict[str, str]] = field(default_factory=dict)
    rejected: dict[str, dict[str, list[int]]] = field(default_factory=dict)

    def trim_of(self, scan) -> float:
        """Seconds left off the start of ``scan``: its own, else the file's."""
        return float(self.scan_trim.get(str(scan), self.trim_s))

    def set_trim(self, seconds: float | None, scan=None) -> None:
        """Set the file's trim, or ``scan``'s own; None gives a scan back the file's."""
        if seconds is not None and seconds < 0:
            raise ValueError(f"a trim is 0 s or more, got {seconds}")
        if scan is None:
            self.trim_s = float(seconds or 0.0)
        elif seconds is None:
            self.scan_trim.pop(str(scan), None)
        else:
            self.scan_trim[str(scan)] = float(seconds)

    def layout_of(self, scan) -> Layout | None:
        """The layout listing ``scan``, else the one listing no scans."""
        scan = str(scan)
        listed = next((lay for lay in self.layouts if scan in lay.scans), None)
        return listed or next((lay for lay in self.layouts if not lay.scans), None)

    def roi_names(self, scan) -> dict[int, str]:
        """``{roi: domain}`` in ``scan``'s layout, of the domains that take whole ROIs; an ROI in several takes the last."""
        layout = self.layout_of(scan)
        if layout is None:
            return {}
        return {
            int(roi): d.name
            for d in domains_from_json(layout.domains)
            if d.pixels == "all"
            for roi in d.rois
        }

    def name_roi(self, scan, roi: int, name: str, n_rois: int, scans=()) -> None:
        """Move ``roi`` out of the domain that names it into the domain ``name``
        of ``scan``'s layout, so ROIs given one name are one domain; an empty
        name gives back ``roi<k>``. A scan with no layout first gets one domain
        per ROI, shared by ``scans``.
        """
        roi, name = int(roi), str(name).strip() or f"roi{int(roi)}"
        layout = self.layout_of(scan) or Layout(
            list(scans) or [scan], {f"roi{i}": [i] for i in range(n_rois)}
        )
        domains = domains_from_json(layout.domains)
        old = next((d for d in reversed(domains) if roi in d.rois), None)
        if old is not None and old.name == name:
            return
        out = {}
        for d in domains:
            rois = [r for r in d.rois if d is not old or r != roi]
            if d.name == name:
                rois.append(roi)
            if rois:
                mask = d.mask and {r: v for r, v in d.mask.items() if r in rois}
                out[d.name] = Domain(d.name, rois, d.pixels, d.fraction, mask).to_json()
            elif name not in layout.domains:
                ## NOTE: a renamed domain keeps its place in the table and its pixel rule
                mask = d.mask and {roi: d.mask[roi]}
                out[name] = Domain(name, [roi], d.pixels, d.fraction, mask).to_json()
        out.setdefault(name, [roi])
        run = layout.run
        if run is not None:
            taken = old is not None and old.name in run
            run = [n for n in run if n in out] + [name] * (taken and name not in run)
        self.put(Layout(layout.scans, out, run))

    def put(self, layout: Layout) -> None:
        """Make ``layout`` the table of its scans: they leave every other
        layout, and a layout left with none is dropped. It takes the place of
        the first layout it emptied.
        """
        taken = set(layout.scans)
        kept, at = [], None
        for lay in self.layouts:
            rest = [s for s in lay.scans if s not in taken]
            if lay.scans and not rest or not lay.scans and not taken:
                at = len(kept) if at is None else at
                continue
            kept.append(
                Layout(rest, lay.domains, lay.run) if rest != lay.scans else lay
            )
        kept.insert(len(kept) if at is None else at, layout)
        self.layouts = kept

    def set_blocks(self, scans, first_env, scan_labels) -> None:
        """Replace the block starts and labels of ``scans``; other scans keep theirs."""
        scans = {str(s) for s in scans}
        starts = {s for s in self.first_env if s not in scans} | {
            str(s) for s in first_env
        }
        self.first_env = sorted(starts, key=_scan_order)
        self.scan_labels = {
            s: v for s, v in self.scan_labels.items() if s not in scans
        } | {str(s): [str(x) for x in v] for s, v in scan_labels.items() if v}

    def block_start(self, scan, scans) -> str | None:
        """The block start ``scan`` falls after among ``scans`` (in order), or None before the first."""
        scans = [str(s) for s in scans]
        upto = scans[: scans.index(str(scan)) + 1] if str(scan) in scans else []
        return next((s for s in reversed(upto) if s in self.first_env), None)

    def to_json(self) -> dict:
        out = {
            "layouts": [lay.to_json() for lay in self.layouts],
            "first_env": list(self.first_env),
            "scan_labels": {s: list(v) for s, v in self.scan_labels.items()},
        }
        if self.labels is not None:
            out["labels"] = list(self.labels)
        if self.trim_s:
            out["trim_s"] = self.trim_s
        if self.scan_trim:
            out["scan_trim"] = dict(self.scan_trim)
        if self.roles:
            out["roles"] = {s: dict(v) for s, v in self.roles.items()}
        if self.pairs:
            out["pairs"] = {s: dict(v) for s, v in self.pairs.items()}
        if self.rejected:
            out["rejected"] = {s: {k: list(v) for k, v in r.items()} for s, r in self.rejected.items()}
        return out

    @classmethod
    def from_json(cls, doc: dict) -> DomainFile:
        """From the file, or the one-table form (``domains``, ``scans`` and ``run`` at the top)."""
        if "layouts" in doc:
            layouts = [
                Layout(lay.get("scans", []), lay.get("domains") or {}, lay.get("run"))
                for lay in doc["layouts"]
            ]
        else:
            layouts = [
                Layout(doc.get("scans", []), doc.get("domains") or {}, doc.get("run"))
            ]
        scan_trim = {str(s): float(v) for s, v in (doc.get("scan_trim") or {}).items()}
        return cls(
            layouts,
            [str(s) for s in doc.get("first_env", [])],
            None if "labels" not in doc else [str(x) for x in doc["labels"]],
            {
                str(s): [str(x) for x in v]
                for s, v in (doc.get("scan_labels") or {}).items()
            },
            float(doc.get("trim_s") or 0.0),
            scan_trim,
            {str(s): {str(k): str(v) for k, v in r.items()} for s, r in (doc.get("roles") or {}).items()},
            {str(s): {str(k): str(v) for k, v in r.items()} for s, r in (doc.get("pairs") or {}).items()},
            {str(s): {str(k): [int(i) for i in v] for k, v in r.items()} for s, r in (doc.get("rejected") or {}).items()},
        )

    @classmethod
    def read(cls, path) -> DomainFile:
        return cls.from_json(json.loads(Path(path).read_text()))

    def write(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2))
        return path


def _scan_order(scan: str):
    return (0, int(scan), "") if scan.isdigit() else (1, 0, scan)


def domains_path(fpath, root=None) -> Path:
    """Where ``fpath``'s domain file is written: ``<stem>.domains.json`` in its ROI folder."""
    return roi_folder(fpath, root) / f"{Path(fpath).stem}{DOMAINS_SUFFIX}"


def find_domains(fpath, root=None) -> Path | None:
    """``fpath``'s domain file, else a ``domains.json`` beside it, else None."""
    path = saved_file(domains_path(fpath, root), fpath, root)
    if path is not None:
        return path
    legacy = Path(fpath).parent / LEGACY_FILE
    return legacy if legacy.is_file() else None


def scan_of(unit) -> str:
    """The scan a unit is in the domain file: ``MSession_0/MUnit_35`` is ``35``."""
    return str(unit).rsplit("_", 1)[-1]


def trim_seconds(fpath, unit, root=None) -> float:
    """Seconds every reader leaves off the start of ``unit`` of ``fpath``; 0 with no domain file."""
    found = find_domains(fpath, root)
    return 0.0 if found is None else DomainFile.read(found).trim_of(scan_of(unit))


def trim_frames(fpath, unit, fs, root=None) -> int:
    """:func:`trim_seconds` in timepoints at ``fs``."""
    return round(trim_seconds(fpath, unit, root) * float(fs or 0.0))


def trimmed_window(frames, n_timepoints: int, trim: int) -> tuple[int, int]:
    """The half-open ``(start, stop)`` window read of a scan of ``n_timepoints``:
    ``frames`` (None: all of it) starting no earlier than ``trim``. The window
    stays in the recording's frames, so what is read sits where it was recorded.
    A trim as long as the scan is not applied: the file's trim leaves a
    shorter scan whole.
    """
    start, stop = (0, int(n_timepoints)) if frames is None else map(int, frames)
    if trim < n_timepoints:
        start = max(start, int(trim))
    if start >= stop:
        raise ValueError(
            f"a trim of {trim} frames leaves nothing of frames {start} to {stop}"
        )
    return start, stop


def write_trim(fpath, seconds: float | None, unit=None, root=None) -> Path:
    """Store the trim of ``fpath`` (``unit`` None) or of one unit in its domain
    file, writing one with no layouts when there is none yet.
    """
    found = find_domains(fpath, root)
    book = DomainFile() if found is None else DomainFile.read(found)
    book.set_trim(seconds, None if unit is None else scan_of(unit))
    return book.write(domains_path(fpath, root))


def write_role(fpath, unit, row: str, role: str, root=None) -> Path:
    """Store ``row``'s role in ``unit`` (spine or shaft; empty takes it off) in ``fpath``'s domain file."""
    return _write_row(fpath, unit, "roles", row, str(role), root)


def write_pair(fpath, unit, spine: str, shaft: str, root=None) -> Path:
    """Store the shaft row the ``spine`` row of ``unit`` is paired with (empty: the nearest) in ``fpath``'s domain file."""
    return _write_row(fpath, unit, "pairs", spine, str(shaft), root)


def write_rejected(fpath, unit, row: str, frames, root=None) -> Path:
    """Store the recording frames of ``row``'s rejected events in ``unit`` (none: every event counts) in ``fpath``'s domain file."""
    return _write_row(fpath, unit, "rejected", row, sorted({int(i) for i in frames}), root)


def _write_row(fpath, unit, table: str, row: str, value, root) -> Path:
    """Set ``row``'s entry in the domain file's ``table`` of ``unit``; an empty ``value`` takes it out."""
    found = find_domains(fpath, root)
    book = DomainFile() if found is None else DomainFile.read(found)
    entries = getattr(book, table)
    rows = entries.setdefault(scan_of(unit), {})
    if value:
        rows[str(row)] = value
    else:
        rows.pop(str(row), None)
    if not rows:
        del entries[scan_of(unit)]
    return book.write(domains_path(fpath, root))


def write_roi_name(fpath, unit, roi: int, name: str, n_rois: int, scans=(), root=None):
    """:meth:`DomainFile.name_roi` on ``fpath``'s domain file, written back."""
    found = find_domains(fpath, root)
    book = DomainFile() if found is None else DomainFile.read(found)
    book.name_roi(scan_of(unit), roi, name, n_rois, [scan_of(s) for s in scans])
    return book.write(domains_path(fpath, root))


def write_membership(fpath, unit, name: str, roi: int, member: bool, start: dict, root=None) -> Path:
    """Put ``roi`` into the domain ``name`` of ``unit``'s layout, or take it out, and save the domain file.

    An ROI may sit in several domains. A unit with no layout gets one of its
    own from ``start`` (``{name: rois}``); a domain left with no ROI is
    dropped, and so is a layout left with no domain.
    """
    found = find_domains(fpath, root)
    book = DomainFile() if found is None else DomainFile.read(found)
    scan, roi = scan_of(unit), int(roi)
    layout = book.layout_of(scan) or Layout([scan], start or {name: [roi]})
    out = {}
    for d in domains_from_json(layout.domains):
        rois = list(d.rois)
        if d.name == name:
            rois = sorted({*rois, roi}) if member else [r for r in rois if r != roi]
        if rois:
            mask = d.mask and {r: v for r, v in d.mask.items() if r in rois}
            out[d.name] = Domain(d.name, rois, d.pixels, d.fraction, mask).to_json()
    if member:
        out.setdefault(name, [roi])
    if out:
        run = None if layout.run is None else [n for n in layout.run if n in out]
        book.put(Layout(layout.scans, out, run))
    else:
        book.layouts = [lay for lay in book.layouts if lay is not layout]
    return book.write(domains_path(fpath, root))


def drawn_domain_name(record) -> str:
    """The domain a drawn ROI is run as, ``uid<uid>``: its id in the store, which a new label or a deleted neighbour never changes."""
    return f"uid{int(record.uid)}"


def line_label(roi: int, names: dict[int, str]) -> str:
    """``ROI 6 (apical1)``: a line or patch with the name its domain gives it, ``ROI 6`` with none of its own."""
    name = names.get(roi)
    return f"ROI {roi}" if name in (None, f"roi{roi}") else f"ROI {roi} ({name})"


def domain_means(lines: np.ndarray, domains: dict, sizes: dict[int, int]) -> dict:
    """``{name: trace}`` for every whole-ROI domain: its lines' means weighted
    by their pixel counts (``sizes``), which is the mean of all its pixels.
    Domains with a pixel rule, or naming a line ``lines`` lacks, are left out.
    """
    out = {}
    for d in domains_from_json(domains):
        if d.pixels != "all" or max(d.rois) >= len(lines):
            continue
        weights = np.array([sizes.get(r, 1) for r in d.rois], np.float64)
        out[d.name] = (weights @ lines[d.rois] / weights.sum()).astype(np.float32)
    return out
