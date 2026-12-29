"""The stack annotator offscreen, on a small synthetic stack: build, paint, fill, trace, undo."""

from pathlib import Path

import fastplotlib as fpl
import h5py
import numpy as np
import pygfx
import pytest
import skimage.draw
from click.testing import CliRunner

pytest.importorskip("skan")
pytest.importorskip("fastplotlib")

from fastplotlib.widgets.nd_widget._async import run_sync

from mbo_utilities.cli import main
from mbo_utilities.gui import DataVis, stack_annotate
from mbo_utilities.gui.manual_roi import attach_roi_widget
from tests.test_mesc_placement import N_LINES, PICTURE_AT, STACK_CORNER, UM_PER_PX, tissue, write_scan, write_stack

N_Z, N_Y, N_X = 8, 64, 64
VOXEL_UM = (2.0, 0.5, 0.5)


def render(state) -> np.ndarray:
    """Draw the figure, imgui panels included; the NDWidget fetches on the event loop, which nothing runs here."""
    for nd_image in state.nd_images.values():
        run_sync(nd_image._set_indices_())
    for _ in range(2):
        frame = np.asarray(state.viewer.figure.canvas.draw())
    return frame


def click(state, subplot: tuple, x: float, y: float) -> None:
    """Press and release at a world position of one 2D subplot, found from the corners of its viewport."""
    view = state.viewer.figure[subplot]
    left, top, width, height = view.viewport.rect
    near = view.map_screen_to_world((left + 1, top + 1))
    far = view.map_screen_to_world((left + width - 1, top + height - 1))
    screen_x = left + 1 + (x - near[0]) / (far[0] - near[0]) * (width - 2)
    screen_y = top + 1 + (y - near[1]) / (far[1] - near[1]) * (height - 2)
    for kind in ("pointer_down", "pointer_up"):
        view.renderer.handle_event(pygfx.PointerEvent(type=kind, x=screen_x, y=screen_y, button=1, modifiers=[]))


@pytest.fixture
def state_scan(tmp_path):
    """The annotator on a Z-stack with a line scan of the same tissue placed on it (``tests.test_mesc_placement``)."""
    path = tmp_path / "scan.mesc"
    volume = tissue()
    with h5py.File(path, "w") as f:
        write_stack(f.create_group("MSession_0"), volume, STACK_CORNER)
    write_scan(path, volume)
    state = stack_annotate.build(filepath_stack=str(path), unit="MUnit_0", scan=(str(path), "MUnit_1"))
    state.scan_job.result()
    render(state)
    return state


@pytest.fixture
def two_stacks_mesc(tmp_path):
    """A .mesc with two Z-stacks (MUnit_0, MUnit_2) and a time series between them, two channels each."""
    path = tmp_path / "two_stacks.mesc"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        session = f.create_group("MSession_0")
        for k, (method_type, shape) in enumerate([(2, (12, 64, 48)), (1, (30, 64, 48)), (2, (8, 40, 40))]):
            unit = session.create_group(f"MUnit_{k}")
            unit.attrs.update(
                {"MethodType": method_type, "VecChannelsSize": 2, "TStepInMs": 33.0, "MeasurementDatePosix": 1, "Comment": f"unit {k}"}
            )
            for c in range(2):
                unit.create_dataset(f"Channel_{c}", data=rng.integers(0, 4000, shape).astype(np.uint16))
    return path


@pytest.fixture
def state(tmp_path):
    rng = np.random.default_rng(0)
    volume = rng.normal(10.0, 1.0, (1, N_Z, N_Y, N_X)).astype(np.float32)  ## TZYX
    for z in range(N_Z):
        rr, cc = skimage.draw.line(10, 5 + 4 * z, 50, 20 + 4 * z)
        volume[0, z, rr, cc] = 100.0
    filepath_stack = tmp_path / "stack.npy"
    np.save(filepath_stack, volume)
    state = stack_annotate.build(filepath_stack=str(filepath_stack), voxel_um=VOXEL_UM)
    state.widget.store.add_label_name("dendrite")
    render(state)
    return state


def test_a_stack_opens_in_four_views_and_draws(state):
    assert state.arr.shape[-3:] == (N_Z, N_Y, N_X)
    assert set(state.nd_images) >= {"xz", "yz", "volume"}
    assert render(state).std() > 0


def test_the_crosshair_marks_where_the_side_views_cut_xy_and_hides(state):
    stack_annotate.move_crosshair(state=state, y=20, x=30)
    assert set(state.guides["xy_y"].data[:, 1]) == {20}
    assert set(state.guides["xy_x"].data[:, 0]) == {30}
    stack_annotate.show_crosshair(state=state, visible=False)
    assert not any(graphic.visible for graphic in state.guides.values())
    stack_annotate.show_crosshair(state=state, visible=True)
    assert all(graphic.visible for graphic in state.guides.values())


def test_the_3d_slices_and_guide_lines_follow_the_crosshair(state):
    stack_annotate.move_crosshair(state=state, y=40, x=12, z=5)
    render(state)
    z_px = 5 * VOXEL_UM[0] / VOXEL_UM[2]
    assert state.graphics_slice["z"].plane == pytest.approx((0, 0, 1, -z_px))
    assert state.graphics_slice["y"].plane == pytest.approx((0, 1, 0, -40))
    assert state.graphics_slice["x"].plane == pytest.approx((1, 0, 0, -12))
    assert state.outlines_slice["z"].data.value[:, 2] == pytest.approx(z_px)
    assert state.guides["xy_x"].data.value[:, 0] == pytest.approx(12)
    assert state.guides["xy_y"].data.value[:, 1] == pytest.approx(40)


def test_a_click_on_a_side_view_goes_to_the_plane_drawn_there(state):
    """XZ draws plane k half a plane either side of k plane spacings; the click and the guide follow that."""
    z_scale = state.z_scale
    drawn = state.nd_images["xz"].graphic.world_object.get_world_bounding_box()[:, 1]
    assert drawn == pytest.approx((-0.5 * z_scale, (N_Z - 0.5) * z_scale))
    for depth_planes, plane in ((4.6, 5), (5.4, 5), (2.9, 3)):
        click(state, stack_annotate.SUBPLOT_XZ, x=30, y=depth_planes * z_scale)
        assert stack_annotate.view_position(state=state)[0] == plane
    assert state.guides["xz_z"].data.value[:, 1] == pytest.approx(3 * z_scale)
    assert state.crosshair[1] == 30


@pytest.mark.slow
def test_a_scan_is_drawn_on_the_stack_where_it_was_placed(state_scan):
    layer = state_scan.scan
    column, row, plane = PICTURE_AT
    assert state_scan.placement.placed and [record["roi"] for record in layer.records] == list(range(N_LINES))
    for i, outline in enumerate(layer.outlines):
        ## NOTE: line i starts 4 + 7 i, 5 + 8 i um into the picture (line_ends); a pixel's centre is half a pixel in
        start = (column + (4 + 7 * i) / UM_PER_PX - 0.5, row + (5 + 8 * i) / UM_PER_PX - 0.5)
        assert outline[0] == pytest.approx(start, abs=2.5)
    assert {record["slice"] for record in layer.records} == {plane}
    assert stack_annotate.view_position(state=state_scan)[0] == plane
    assert state_scan.crosshair == pytest.approx(layer.outlines[0].mean(axis=0)[::-1], abs=1)
    assert render(state_scan).std() > 0


@pytest.mark.slow
def test_a_scan_roi_shows_on_its_slice_and_where_the_side_views_cut_it(state_scan):
    layer = state_scan.scan
    depth = PICTURE_AT[2] * state_scan.z_scale
    assert all(layer.lines["xy"].visibles) and all(layer.lines["3d"].visibles)
    assert list(layer.lines["xz"].visibles) == [True] + [False] * (N_LINES - 1)
    for view, axis in (("xz", 1), ("yz", 0)):
        assert layer.lines[view].visibles[0]
        assert layer.lines[view].graphics[0].data.value[:, axis] == pytest.approx(depth)
    assert layer.lines["3d"].graphics[0].data.value[:, 2] == pytest.approx(depth)
    stack_annotate.go_to_scan_roi(state=state_scan, index=N_LINES - 1)
    assert list(layer.lines["xz"].visibles) == [False] * (N_LINES - 1) + [True]
    stack_annotate.move_crosshair(state=state_scan, y=0, x=0, z=PICTURE_AT[2] + 2)
    assert not any(layer.lines["xy"].visibles) and not any(layer.lines["xz"].visibles)
    assert all(layer.lines["3d"].visibles)
    layer.visible = False
    stack_annotate.show_scan_position(state=state_scan, indices=state_scan.viewer.ndwidget.indices)
    assert not any(layer.lines["3d"].visibles)


@pytest.mark.slow
def test_a_scan_is_not_traced_unasked_and_its_rois_are_routed_from_the_soma(state_scan):
    assert state_scan.trace_job is None and len(state_scan.trace.trace.paths) == 0
    assert state_scan.route_job is None and not state_scan.routes
    stack_annotate.mark_soma(state=state_scan)
    render(state_scan)
    assert state_scan.route_job is not None
    state_scan.route_job.result()
    render(state_scan)
    assert set(state_scan.routes) == {record["roi"] for record in state_scan.scan.records}
    ## NOTE: the scan opens on its first ROI, so the soma marked at the crosshair sits on that ROI's middle
    lengths = [state_scan.routes[record["roi"]][0] for record in state_scan.scan.records]
    assert lengths[0] == pytest.approx(0.0, abs=1.0) and all(length > 0 for length in lengths[1:])
    stack_annotate.go_to_scan_roi(state=state_scan, index=N_LINES - 1)
    render(state_scan)
    assert ("route", "xy") in state_scan.trace.marks and ("soma", "xy") in state_scan.trace.marks
    assert state_scan.trace_job is None and len(state_scan.trace.trace.paths) == 0


def test_a_scan_the_stack_does_not_match_is_not_drawn(tmp_path):
    path = tmp_path / "scan.mesc"
    with h5py.File(path, "w") as f:
        write_stack(f.create_group("MSession_0"), tissue(seed=1), STACK_CORNER)
    write_scan(path, tissue(seed=0))
    state = stack_annotate.build(filepath_stack=str(path), unit="MUnit_0", scan=(str(path), "MUnit_1"))
    state.scan_job.result()
    render(state)
    assert state.scan is None and not state.placement.placed


def test_the_3d_slices_start_hidden_and_the_3d_colorbar_follows_the_channel(state):
    assert not state.show_slices and not any(graphic.visible for graphic in state.graphics_slice.values())
    vmin, vmax = state.limits[0]
    assert state.colorbar_3d.vmin == pytest.approx(vmin) and state.colorbar_3d.vmax == pytest.approx(vmax)
    state.colorbar_3d.vmax = vmax / 2
    assert all(graphic.vmax == pytest.approx(vmax / 2) for graphic in state.graphics_slice.values())
    assert state.nd_images["volume"].graphic.vmax == pytest.approx(vmax / 2)


@pytest.mark.slow
def test_the_3d_mask_shows_the_bright_pieces_and_keeps_the_one_at_the_crosshair(state):
    mask = state.mask
    mask.on, mask.dirty, mask.min_piece_voxels, mask.range_percentile = True, True, 20, (98.5, 100.0)
    render(state)
    ## NOTE: the second draw of render often takes the small stack's pieces already
    if mask.job is not None:
        mask.job.result()
        render(state)
    ## NOTE: each plane's line sits 4 px from the next plane's, so every plane holds one piece
    assert mask.n_shown == N_Z
    floor = state.stack.min()
    stack_annotate.move_crosshair(state=state, y=30, x=25, z=3)
    stack_annotate.pick_piece(state=state, keep=True)
    assert mask.n_shown == 1
    assert state.stack_3d[0, 3].max() == state.stack[0, 3].max() and state.stack_3d[0, 0].max() == floor
    assert np.asarray(state.nd_images["volume"].graphic.data.value)[3].max() == state.stack[0, 3].max()
    stack_annotate.pick_piece(state=state, keep=False)
    assert mask.n_shown == 0 and state.stack_3d[0].max() == floor
    mask.on = False
    stack_annotate.show_volume_mask(state=state)
    assert np.array_equal(state.stack_3d, state.stack)


def test_the_brush_paints_and_erases_through_masknmfs_brush_layer(state):
    widget, store = state.widget, state.widget.store
    state.brush.radius = 2
    stack_annotate.stamp(state=state, point=(20, 20))
    stack_annotate.stamp(state=state, point=(40, 20))
    assert set(np.unique(state.brush.strokes["xy"])) == {0, stack_annotate.BRUSH_PAINT}
    ## NOTE: a disk on every pixel of the drag leaves a band one brush wide, round at both ends
    assert state.brush.strokes["xy"][18:23, 20:41].all() and not state.brush.strokes["xy"][17, :].any()
    stack_annotate.commit_stroke(state=state)
    area = store.rois[0].area
    state.brush.erasing, state.brush.last = True, None
    stack_annotate.stamp(state=state, point=(30, 20))
    assert set(np.unique(state.brush.strokes["xy"])) == {0, stack_annotate.BRUSH_ERASE}
    stack_annotate.commit_stroke(state=state)
    assert len(store.rois) == 1 and store.rois[0].area == area - 13
    assert not store.mask(widget.selected)[20, 30]


def test_a_brush_stroke_on_xy_is_one_roi_on_that_plane_and_undo_takes_it_back(state):
    widget, store = state.widget, state.widget.store
    state.viewer.indices[widget.zdim] = 3
    render(state)
    state.brush.active = True
    for point in ((20, 20), (22, 24), (24, 28)):
        stack_annotate.stamp(state=state, point=point)
    stack_annotate.commit_stroke(state=state)
    assert [store.roi_z(i) for i in range(len(store.rois))] == [3]
    widget.undo()
    assert len(store.rois) == 0


def test_fill_between_adds_one_roi_per_plane_between_two_in_the_first_ones_class(state):
    widget, store = state.widget, state.widget.store
    for z in (1, 5):
        mask = np.zeros((N_Y, N_X), bool)
        mask[20:30, 10 + 4 * z : 20 + 4 * z] = True
        store.set_class(store.add_roi(z, mask), 0)
    widget.buffer = [(-1, 0), (-1, 1)]
    stack_annotate.fill_between(state=state)
    assert sorted(store.roi_z(i) for i in range(len(store.rois))) == [1, 2, 3, 4, 5]
    assert {roi.class_index for roi in store.rois} == {0}
    render(state)


@pytest.mark.slow
def test_one_undo_history_covers_rois_and_trace_edits(state):
    widget, store = state.widget, state.widget.store
    stack_annotate.start_trace(state=state)
    state.trace_job.result()
    render(state)
    layer = state.trace
    assert layer is not None and len(layer.trace.paths) > 0
    widget._push_undo()
    store.add_roi(2, np.pad(np.ones((4, 4), bool), ((10, N_Y - 14), (10, N_X - 14))))
    n_paths = len(layer.trace.paths)
    layer.picked_paths = {next(iter(layer.trace.paths))}
    stack_annotate.edit_trace(state=state, action="delete")
    assert len(layer.trace.paths) == n_paths - 1
    widget.undo()
    assert len(layer.trace.paths) == n_paths and len(store.rois) == 1
    widget.undo()
    assert len(store.rois) == 0


def test_a_folder_that_refuses_the_trace_is_told_in_the_panel(state):
    folder = Path(state.widget._save_target()).parent
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.write_text("")
    stack_annotate.save_trace(state=state)
    assert state.widget._save_error.startswith("save failed: ")
    render(state)
    folder.unlink()
    stack_annotate.save_trace(state=state)
    assert state.widget._save_error is None


@pytest.mark.slow
def test_a_saved_trace_sits_beside_the_rois_zarr_and_opens_with_the_stack(state):
    stack_annotate.start_trace(state=state)
    state.trace_job.result()
    render(state)
    stack_annotate.save_trace(state=state)
    filepath = Path(stack_annotate.filepath_trace(state=state))
    assert filepath.name == "stack.trace.zarr" and filepath.parent == Path(state.widget._save_target()).parent
    reopened = stack_annotate.build(filepath_stack=state.filepath_stack, voxel_um=VOXEL_UM)
    assert len(reopened.trace.trace.paths) == len(state.trace.trace.paths)
    assert reopened.trace.trace.channel == state.trace.trace.channel
    assert not reopened.trace.show_paths and not reopened.trace.show_links


def test_a_short_unit_name_opens_that_z_stack(two_stacks_mesc):
    state = stack_annotate.build(filepath_stack=str(two_stacks_mesc), unit="MUnit_2", voxel_um=VOXEL_UM)
    assert state.arr.unit_key == "MSession_0/MUnit_2" and state.arr.shape[-3:] == (8, 40, 40)


def test_a_unit_that_is_not_a_z_stack_is_refused_with_the_z_stacks_named(two_stacks_mesc):
    with pytest.raises(ValueError, match="MUnit_1 is not a Z-stack.*MSession_0/MUnit_0, MSession_0/MUnit_2"):
        stack_annotate.open_stack(filepath_stack=str(two_stacks_mesc), unit="MUnit_1", voxel_um=VOXEL_UM)


def test_the_cli_lists_the_z_stacks_of_a_file_with_several_and_opens_none(two_stacks_mesc):
    result = CliRunner().invoke(main, ["stack-annotate", str(two_stacks_mesc)])
    assert result.exit_code != 0
    assert "MUnit_0   2 x 12 x 64 x 48" in result.output and "MUnit_2   2 x 8 x 40 x 40" in result.output
    assert "MUnit_1" not in result.output and "--unit MUnit_2" in result.output


def test_the_cli_hands_the_scan_and_the_file_that_holds_it_to_the_window(two_stacks_mesc, tmp_path, monkeypatch):
    built = {}
    monkeypatch.setattr(stack_annotate, "build", built.update)
    monkeypatch.setattr(fpl.loop, "run", dict)
    other = tmp_path / "recording.mesc"
    other.touch()
    for scan_file, held_by in (([], two_stacks_mesc), (["--scan-file", str(other)], other)):
        args = ["stack-annotate", str(two_stacks_mesc), "--unit", "MUnit_0", "--scan", "MUnit_1", *scan_file]
        assert CliRunner().invoke(main, args, catch_exceptions=False).exit_code == 0
        assert built["scan"] == (str(held_by), "MUnit_1") and built["unit"] == "MUnit_0"


@pytest.mark.slow
def test_rois_drawn_here_are_the_studios_rois_for_that_unit_and_back(two_stacks_mesc):
    state = stack_annotate.build(filepath_stack=str(two_stacks_mesc), unit="MUnit_2", voxel_um=VOXEL_UM)
    store = state.widget.store
    store.add_label_name("spine")
    mask = np.zeros((40, 40), bool)
    mask[10:20, 10:20] = True
    store.set_class(store.add_roi(store.plane_of({"c": 0, "z": 3}), mask), 0)
    state.widget.save()
    vis = DataVis(str(two_stacks_mesc), unit="MSession_0/MUnit_2", size=(640, 480))
    try:
        studio = attach_roi_widget(vis.widget)
        assert studio._save_target() == state.widget._save_target()
        assert [(studio.store.roi_z(0), studio.store.roi_c(0))] == [(3, 0)] and studio.store.label_names == ("spine",)
        studio.store.add_roi(studio.store.plane_of({"Channel": 1, "Z-plane": 5}), mask)
        studio.save()
    finally:
        vis.close()
    reopened = stack_annotate.build(filepath_stack=str(two_stacks_mesc), unit="MUnit_2", voxel_um=VOXEL_UM).widget.store
    assert sorted((reopened.roi_z(i), reopened.roi_c(i)) for i in range(len(reopened.rois))) == [(3, 0), (5, 1)]
