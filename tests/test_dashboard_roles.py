"""Spines and shafts on the dashboard: drawn on the scan, marked, paired, and their events reviewed."""

import h5py
import numpy as np
import pytest

pytest.importorskip("fastplotlib")

from rendercanvas.offscreen import RenderCanvas

from mbo_utilities.annotation.domains import DomainFile, domains_path, write_role
from mbo_utilities.annotation.ngff import RoiFile
from mbo_utilities.annotation.paths import labels_path
from mbo_utilities.arrays.mesc_geometry import frame_to_tissue
from mbo_utilities.dashboard import (
    ReadoutSettings,
    add_drawn,
    compute_events,
    drawn_rois,
    edit_drawn,
    load_rows,
    pair_spines,
    split_rejected,
    vnoiser_domains,
)
from mbo_utilities.gui.dashboard_app import DashboardApp
from mbo_utilities.gui.imgui.polygon import fill_polygon
from mbo_utilities.gui.window_server import CanvasWindow
from mbo_utilities.reader import imread
from tests.test_dashboard import mbo_dir, mesc_with_conversion, wait  # noqa: F401
from tests.test_mesc import mesc_path  # noqa: F401

UNIT = "MSession_0/MUnit_1"  # 4 patches, 2 channels


@pytest.fixture
def patches(mesc_path, tmp_path, mbo_dir):  # noqa: F811
    """A copy of the synthetic file whose unit of patches the tests draw on."""
    path = tmp_path / "rec.mesc"
    path.write_bytes(mesc_path.read_bytes())
    return path


def square(x, y, size):
    return np.array([(x, y), (x + size, y), (x + size, y + size), (x, y + size)], np.float32)


def draw(path, arr, polygon, z=0, role=""):
    return add_drawn(path, arr, polygon, fill_polygon(polygon, arr.ny, arr.nx), z, 0, role)


@pytest.mark.parametrize(
    ("outline", "far"),
    [
        ([[0, 10, 10, 0], [0, 0, 4, 4]], (10, 4)),
        ([[0, 5, 10, 10, 5, 0], [0, 0, 0, 4, 4, 4]], (10, 4)),
        ([[0, 10], [0, 0]], (10, 0)),
    ],
)
def test_a_pixel_sits_where_its_patch_was_scanned(outline, far):
    corners = frame_to_tissue(outline, [(-0.5, -0.5), (19.5, 7.5)], ny=8, nx=20)
    np.testing.assert_allclose(corners, [(0, 0), far])


def test_a_drawn_roi_is_saved_for_the_studio_and_read_alone(patches, monkeypatch):
    arr = imread(patches, unit=UNIT)
    first = draw(patches, arr, square(1, 1, 4), z=2, role="spine")
    rows = load_rows(patches, UNIT)
    contents = RoiFile.load(labels_path(patches, "MSession_0_MUnit_1"))
    assert contents.store.plane_axes == (("Channel", 2), ("ROI", 4))
    assert contents.store.label_names == ("spine",)
    drawn = rows[-1]
    assert (drawn.source, drawn.name, drawn.z) == ("drawn", f"spine {first}", 2)
    np.testing.assert_allclose(drawn.F, np.asarray(arr[:, 0, 2])[:, 1:6, 1:6].mean((1, 2)), rtol=1e-5)

    monkeypatch.setattr("mbo_utilities.analysis.linescan.unit_roi_means", None)
    second = draw(patches, arr, square(2, 2, 3), z=0)
    again = load_rows(patches, UNIT)
    assert [r.uid for r in again if r.source == "drawn"] == [first, second]


@pytest.mark.slow
def test_a_role_stays_with_its_roi_when_one_before_it_is_deleted(patches):
    arr = imread(patches, unit=UNIT)
    uids = [draw(patches, arr, square(k, 1, 3)) for k in (0, 2, 4)]
    edit_drawn(patches, arr, uids[2], role="shaft")
    edit_drawn(patches, arr, uids[0], delete=True)
    store = drawn_rois(patches, arr).store
    assert [(r.uid, store.label_names[r.class_index] if r.class_index >= 0 else "") for r in store.rois] == [
        (uids[1], ""),
        (uids[2], "shaft"),
    ]
    with pytest.raises(ValueError, match="no longer"):
        edit_drawn(patches, arr, uids[0], role="spine")


def test_an_roi_of_a_few_pixels_is_refused(patches):
    arr = imread(patches, unit=UNIT)
    with pytest.raises(ValueError, match="under 9 pixels"):
        draw(patches, arr, square(1, 1, 1))
    assert drawn_rois(patches, arr) is None


def test_a_spine_takes_the_shaft_picked_for_it_else_the_nearest():
    nan = [np.nan] * 3
    positions = np.array([[0, 0, 0], [9, 0, 0], [1, 0, 0], [10, 0, 0], nan], float)
    assert pair_spines([0, 1], [2, 3], positions, None) == [(0, 2), (1, 3)]
    assert pair_spines([0, 1], [2, 3], positions, [3, None, None, None, None]) == [(0, 3), (1, 3)]
    # a spine with no position leaves the others their pairs
    assert pair_spines([0, 4], [2, 3], positions, None) == [(0, 2)]
    assert pair_spines([4], [2], positions, None) == [(4, 2)]


def test_rejected_events_count_nowhere():
    fs = 100.0
    t = np.arange(1000) / fs
    traces = np.random.default_rng(0).normal(0, 0.1, (2, 1000))
    for k in (200, 500, 800):
        traces[:, k] += 10
    settings = ReadoutSettings(global_rows=2, before_ms=50, after_ms=50, coincidence_ms=10)
    positions, distances = np.zeros((2, 3)), np.zeros((2, 2))
    args = (["spine", "shaft"], t, traces, fs, (0.0, 10.0), settings, ["a", "b"], positions, distances)
    assert compute_events(*args).count["global"].tolist() == [3, 3]
    e = compute_events(*args, rejected=[np.array([5.0]), np.array([5.0])])
    assert e.count["global"].tolist() == [2, 2]
    np.testing.assert_allclose(e.rejected[0], [5.0])
    # the patch under the spine sees its events too, and says nothing on whether they are local
    alone = (["spine", ""], *args[1:])
    traces[0, 300] += 10
    traces[1, 300] += 10
    assert compute_events(*alone).count["local"][0] == 0
    assert compute_events(*alone, counted=np.array([True, False])).count["local"][0] == 4
    kept, out = split_rejected(np.array([200, 500]), t, [5.004], 0.005)
    assert (kept.tolist(), out.tolist()) == ([200], [500])


@pytest.mark.slow
def test_the_window_draws_marks_pairs_and_rejects(patches):
    app = DashboardApp(patches, unit="MUnit_1", served=True)
    canvas = RenderCanvas(size=(1200, 800))
    window = CanvasWindow(canvas, app.draw_page, app.close, app.attach)
    window.show()
    wait(app)
    settle(app, canvas)
    lines = [r.key for r in app.rows]
    app._set_x = (0.0, app.duration[1] / 2)
    canvas.draw()
    view = app.x_view
    for role, x in (("spine", 0), ("shaft", 4)):
        app.start_drawing()
        app.scan_role = role
        settle(app, canvas)
        assert app.scan_rect[0] + app.scan_rect[2] <= 1200 and app.scan_rect[2] > 200
        app.write(app.add_roi, square(x, 1, 3))
        settle(app, canvas)
        assert not app.error
    spine, shaft = (next(r for r in app.rows if app._role(r) == role) for role in ("spine", "shaft"))
    assert {spine.key, shaft.key} <= app.picked and [r.key for r in app.rows][: len(lines)] == lines
    np.testing.assert_allclose(app.x_view, view, atol=1e-3)
    assert [(a.key, b.key) for a, b in app.role_pairs()] == [(spine.key, shaft.key)]
    app.write(app.set_pair, spine, shaft)
    assert DomainFile.read(domains_path(patches)).pairs == {"1": {f"uid{spine.uid}": f"uid{shaft.uid}"}}

    app.scan_points, app.scan_movie, app.cursor = None, True, 0.0
    settle(app, canvas)
    assert app._scan_shown[0] == "movie"
    app.write(app.set_role, spine, "")
    assert app._role(spine) == "" and spine.name == f"drawn {spine.uid}"
    app.write(app.delete_roi, shaft)
    assert not app.error and shaft not in app.rows
    assert not DomainFile.read(domains_path(patches)).pairs
    window.close()


def test_events_are_stepped_through_and_rejected(tmp_path, mbo_dir):  # noqa: F811
    path = mesc_with_conversion(tmp_path, frames=2000)
    with h5py.File(path, "a") as f:
        page = np.random.default_rng(0).integers(1000, 1010, f["MSession_0/MUnit_35/Channel_0"].shape)
        for frame in (300, 900, 1500):
            page[0, 2 * frame : 2 * frame + 2] += 5000
        f["MSession_0/MUnit_35/Channel_0"][...] = page.astype(np.uint16)
    app = DashboardApp(path, unit="MUnit_35", served=True)
    wait(app)
    app.readout.skip_s = 0.0
    app.show_events = True
    wait(app)
    row = app._reviewed_row()
    times, out = app._event_times(row)
    assert times.size == 3 and not out.any()
    app.cursor = app.duration[0]
    app.step_event(1)
    assert app.cursor == pytest.approx(times[times > app.duration[0]][0])
    app.reject_event()
    wait(app)
    at = app.cursor
    times, out = app._event_times(row)
    assert out.sum() == 1 and times[out][0] == pytest.approx(at)
    assert DomainFile.read(domains_path(path)).rejected == {"35": {app.row_id(row): [round(at * row.fs)]}}
    app.reject_event()
    wait(app)
    assert not app._event_times(row)[1].any()
    assert not DomainFile.read(domains_path(path)).rejected
    app.close()


def test_a_role_4_1_saved_under_a_drawn_rois_name_still_holds(patches):
    arr = imread(patches, unit=UNIT)
    uid = draw(patches, arr, square(1, 1, 4))
    edit_drawn(patches, arr, uid, name="head")
    write_role(patches, UNIT, "head", "spine")
    app = DashboardApp(patches, unit="MUnit_1", served=True)
    wait(app)
    row = app.rows[-1]
    assert app._role(row) == "spine"
    settle(app)
    app.write(app.set_role, row, "")
    assert not app.error and app._role(row) == ""
    app.close()


def test_vnoiser_gets_every_patch_and_the_drawn_pixels(patches):
    arr = imread(patches, unit=UNIT)
    uid = draw(patches, arr, square(1, 1, 4), z=3)
    domains = vnoiser_domains(patches, arr)
    assert list(domains) == ["roi0", "roi1", "roi2", "roi3", f"uid{uid}"]
    assert domains[f"uid{uid}"]["rois"] == [3] and len(domains[f"uid{uid}"]["mask"]["3"]) == 25


def settle(app, canvas=None):
    """Draw, or poll, until the scan's thread has nothing left to read."""
    for _ in range(40):
        wait(app)
        while app._scan_job is not None:
            app._poll()
        if canvas is None:
            return
        canvas.draw()
