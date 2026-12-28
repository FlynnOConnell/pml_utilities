"""The windows a browser is served, drawn on an offscreen canvas in place of the http one."""

import numpy as np
import pytest

pytest.importorskip("fastplotlib")

from imgui_bundle import implot
from rendercanvas.offscreen import RenderCanvas

from mbo_utilities.gui.dashboard_app import DashboardApp
from mbo_utilities.gui.window_server import CanvasWindow, intan_window
from tests.test_dashboard import mbo_dir, mesc_with_conversion, wait  # noqa: F401


def frame(canvas) -> np.ndarray:
    return np.asarray(canvas.draw())


def test_the_dashboard_draws_on_a_canvas_with_its_preview(tmp_path, mbo_dir):  # noqa: F811
    path = mesc_with_conversion(tmp_path)
    canvas = RenderCanvas(size=(1200, 800))
    app = DashboardApp(path, unit="MUnit_35", served=True)
    window = CanvasWindow(canvas, app.draw_page, app.close, app.attach)
    window.show()
    wait(app)
    assert app.rows and not app.error
    with_panels = frame(canvas)
    app.show_side(False)
    assert not app.side_shown()
    assert not np.array_equal(with_panels, frame(canvas))
    app.show_preview = True
    before = frame(canvas)
    for shade in (255, 120):
        app._preview = np.full((60, 80, 4), shade, np.uint8)
        app._preview_new = True
        shown = frame(canvas)
        assert not np.array_equal(before, shown)
        before = shown
    assert app._preview_texture.shape == (60, 80, 4)
    window.close()


def test_a_folder_that_refuses_a_save_is_told_in_the_status_line(tmp_path, mbo_dir):  # noqa: F811
    path = mesc_with_conversion(tmp_path)
    app = DashboardApp(path, unit="MUnit_35", served=True)
    wait(app)
    # a file where the ROI folder goes refuses it on every system
    (tmp_path / "rec_processed").write_text("")
    row = app.rows[0]
    for save in ((app.set_role, row, "spine"), (app.save_distances,), (app.set_trim, 0.001)):
        app.write(*save)
        assert app.error.startswith("save failed: ")
    assert not app.roles
    (tmp_path / "rec_processed").unlink()
    app.write(app.set_role, row, "spine")
    assert not app.error and app.roles
    app.close()


def test_a_unit_is_refused_for_an_intan_recording(tmp_path):
    with pytest.raises(ValueError, match="no units"):
        intan_window(tmp_path, "MUnit_1", None)
