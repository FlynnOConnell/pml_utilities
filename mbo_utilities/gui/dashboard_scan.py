"""The dashboard's Scan panel: the pixels of one of the unit's lines or
patches, their mean or the frames at the cursor, with the ROIs drawn on it.

An ROI drawn here is saved in the unit's rois zarr with its role (spine or
shaft) as its class, so the Studio's ROI tool shows the same ROIs. The
recording is read on a thread of the panel's own, ``CHUNK_BYTES`` at a time.

:class:`ScanMixin` holds the drawing, in the manner of ``gui/roi``: it has no
state of its own, every attribute is :class:`~.dashboard_app.DashboardApp`'s.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from imgui_bundle import hello_imgui, imgui, implot
from matplotlib.path import Path as Outline

from mbo_utilities import log
from mbo_utilities.arrays import with_registration
from mbo_utilities.dashboard import ROLES, add_drawn, drawn_label, edit_drawn
from mbo_utilities.gui.dashboard_morphology import CONTRAST_PERCENTILES, open_unit
from mbo_utilities.gui.imgui.lines import line, plot_style, vec4
from mbo_utilities.gui.imgui.polygon import fill_polygon
from mbo_utilities.masknmf.registration import registration_files

logger = log.get("gui.dashboard_scan")

__all__ = ["ScanMixin", "read_frames", "read_mean"]

MEAN_FRAMES = 400  ## the mean is of this many frames, evenly spaced
CHUNK_BYTES = 32_000_000
CHUNKS_KEPT = 12
LIMIT_WINDOWS = 16  ## averaged stretches of a chunk the movie's contrast is taken from
CLOSE_PX = 10.0  ## a click this near the first corner closes the polygon
FREEHAND_PX = 4.0
MIN_EQUAL_ROWS = 10  ## a line scan has a row or a few: drawn square they would vanish
DRAWING_RGB = (1.0, 1.0, 1.0)
NO_ROLE_RGB = (0.75, 0.75, 0.75)


def open_scan(path, unit: str, registered: bool):
    arr = open_unit(path, unit)
    return with_registration(arr, registration_files(arr) if registered else [])


def read_mean(arr, z: int, channel: int) -> np.ndarray:
    """The ``(Y, X)`` mean of ``MEAN_FRAMES`` frames of line or patch ``z``."""
    step = max(arr.shape[0] // MEAN_FRAMES, 1)
    return np.asarray(arr[::step, channel, z], np.float32).mean(axis=0)


def read_frames(arr, z: int, channel: int, start: int, stop: int) -> np.ndarray:
    return np.asarray(arr[start:stop, channel, z])


class ScanMixin:
    """The panel's reading and drawing, and the edits of drawn ROIs."""

    def _reset_scan(self) -> None:
        """Forget the unit shown; a stale thread's answer is dropped by its future no longer being held."""
        self._scan_arr = self._scan_job = None
        self._scan_z = 0
        self._scan_means: dict = {}
        self._scan_chunks: OrderedDict = OrderedDict()
        self._scan_limits: dict = {}
        self._scan_shown: tuple | None = None  ## (tag, limits) of the texture
        self._scan_image = self._scan_texture = self._scan_old = None
        self.scan_points: list | None = None  ## corners placed so far, (x, y) on the plot; None while not drawing
        self._freehand = False
        self._pending_outline = None
        self._menu_row = None
        self._menu_name = ""
        self.scan_note = ""
        self.scan_rect = (0.0, 0.0, 0.0, 0.0)  ## x, y, width and height of the panel's plot in the window
        if self.path is not None and self.unit is not None:
            self._scan_job = ("arr", self._viewer.submit(open_scan, self.path, self.unit, self.registered))

    def _poll_scan(self) -> None:
        if self._scan_job is None or not self._scan_job[1].done():
            return
        (key, future), self._scan_job = self._scan_job, None
        if future.exception() is not None:
            self.scan_note = f"cannot read the scan: {future.exception()}"
            logger.error(self.scan_note)
        elif key == "arr":
            self._scan_arr = future.result()
        elif key[0] == "mean":
            self._scan_means[key[1:]] = future.result()
        else:
            self._scan_chunks[key[1:]] = future.result()
            while len(self._scan_chunks) > CHUNKS_KEPT:
                self._scan_chunks.popitem(last=False)

    def _scan_read(self, key: tuple, function, *args) -> None:
        """Read on the panel's thread, one thing at a time; what is still wanted is asked for again next frame."""
        if self._scan_job is None and not self.scan_note:
            self._scan_job = (key, self._viewer.submit(function, self._scan_arr, *args))

    def _scan_size(self) -> tuple[int, int]:
        """Height and width of the line or patch shown, without the padding the unit's frame gives a smaller one."""
        extents = self._scan_arr.metadata.get("mesc_roi_extents") or []
        if self._scan_z < len(extents):
            return int(extents[self._scan_z]["height"]), int(extents[self._scan_z]["width"])
        return self._scan_arr.shape[-2:]

    def _movie_frame(self) -> tuple[tuple, np.ndarray, tuple] | None:
        """``(tag, image, limits)`` of the frames averaged around the cursor; None until they are read."""
        arr, place = self._scan_arr, (self._scan_z, self.channel)
        n_frames, fs = arr.shape[0], float(arr.fs or 1.0)
        width = min(max(round(self.scan_average_ms * fs / 1000), 1), n_frames)
        first = int(np.clip(round(self.cursor * fs) - width // 2, 0, n_frames - width))
        size = int(np.clip(CHUNK_BYTES // (2 * arr.shape[-1] * arr.shape[-2]), 16, 4096))
        wanted = range(first // size, (first + width - 1) // size + 1)
        for i in wanted:
            if (*place, i) not in self._scan_chunks:
                self._scan_read(("frames", *place, i), read_frames, *place, i * size, min((i + 1) * size, n_frames))
                return None
        after = wanted[-1] + 1
        if self.playing and after * size < n_frames and (*place, after) not in self._scan_chunks:
            self._scan_read(("frames", *place, after), read_frames, *place, after * size, min((after + 1) * size, n_frames))
        parts = []
        for i in wanted:
            self._scan_chunks.move_to_end((*place, i))
            chunk = self._scan_chunks[(*place, i)]
            parts.append(chunk[max(first - i * size, 0) : first + width - i * size])
        image = np.concatenate(parts).mean(axis=0, dtype=np.float32)
        if (*place, width) not in self._scan_limits:
            chunk = self._scan_chunks[(*place, wanted[0])]
            starts = np.linspace(0, max(len(chunk) - width, 0), LIMIT_WINDOWS).astype(int)
            sample = np.stack([chunk[s : s + width].mean(axis=0) for s in starts])
            self._scan_limits[(*place, width)] = tuple(np.percentile(sample, CONTRAST_PERCENTILES))
        return ("movie", *place, first, width), image, self._scan_limits[(*place, width)]

    def _update_scan_texture(self) -> bool:
        """Bring the texture to the image asked for once its pixels are read; returns whether there is one to draw."""
        if self._scan_arr is None:
            return False
        place = (self._scan_z, self.channel)
        found = None
        if self.scan_movie and self.cursor is not None:
            found = self._movie_frame()
        elif place in self._scan_means:
            mean = self._scan_means[place]
            found = ("mean", *place), mean, tuple(np.percentile(mean, CONTRAST_PERCENTILES))
        else:
            self._scan_read(("mean", *place), read_mean, *place)
        if found is not None and found[0] != self._scan_shown:
            tag, image, (low, high) = found
            height, width = self._scan_size()
            grey = (np.clip((image[:height, :width] - low) / max(high - low, 1e-12), 0.0, 1.0) * 255).astype(np.uint8)
            rgba = np.ascontiguousarray(np.dstack([grey, grey, grey, np.full_like(grey, 255)]))
            texture = self._scan_texture
            if texture is not None and hasattr(texture, "write") and texture.shape == rgba.shape:
                texture.write(rgba)
            else:
                ## NOTE: this frame's draw list may still hold the texture before it
                self._scan_old, self._scan_texture = texture, self.make_texture(rgba)
            if self._scan_shown is None or self._scan_shown[1:3] != tag[1:3]:
                self._scan_fit = True
            self._scan_shown = tag
        return self._scan_texture is not None and self._scan_shown[1:3] == place

    def _drawn_here(self) -> list:
        """The rows of the ROIs drawn on the line or patch shown."""
        return [r for r in self.rows if r.source == "drawn" and r.extra["drawn_on"] == self._scan_z and "polygon" in r.extra]

    def start_drawing(self) -> None:
        """Open the panel with the polygon tool on."""
        self.show_scan = True
        self.scan_points = []

    def _draw_scan_toolbar(self) -> None:
        drawing = self.scan_points is not None
        if imgui.button("Stop (esc)" if drawing else "Draw (d)"):
            self.scan_points = None if drawing else []
        imgui.set_item_tooltip("Click the corners of an ROI, or hold the button and trace it; the first corner or enter closes it.")
        for role in ROLES:
            imgui.same_line()
            if imgui.radio_button(role, self.scan_role == role):
                self.scan_role = role
        imgui.set_item_tooltip("The role a new ROI gets. 1 and 2 over an ROI make it a spine or a shaft, 0 neither.")
        n_rois = 1 if self._scan_arr is None else self._scan_arr.shape[2]
        if n_rois > 1:
            imgui.same_line()
            imgui.set_next_item_width(hello_imgui.em_size(5))
            changed, z = imgui.combo("ROI", self._scan_z, [str(k) for k in range(n_rois)])
            if changed:
                self._scan_z, self.scan_points = z, [] if drawing else None
        _, self.scan_movie = imgui.checkbox("movie", self.scan_movie)
        imgui.set_item_tooltip("Show the frames at the cursor instead of the mean; click a trace to move the cursor.")
        if self.scan_movie and self.cursor is None:
            self.cursor = self.x_view[0]
        imgui.begin_disabled(not self.scan_movie)
        imgui.same_line()
        if imgui.button("Pause" if self.playing else "Play"):
            self.toggle_play()
        imgui.same_line()
        imgui.set_next_item_width(hello_imgui.em_size(4))
        _, value = imgui.input_float("average (ms)", self.scan_average_ms, 0.0, 0.0, "%g")
        self.scan_average_ms = max(value, 0.0)
        imgui.end_disabled()
        imgui.same_line()
        _, self.color_by_role = imgui.checkbox("role colors", self.color_by_role)
        imgui.set_item_tooltip("Outlines in their role's color; off, in their trace's.")

    def _draw_scan(self) -> None:
        self._draw_scan_toolbar()
        if not self._update_scan_texture():
            imgui.text_disabled(self.scan_note or "reading the scan...")
            return
        height, width = self._scan_size()
        size = imgui.ImVec2(-1, imgui.get_content_region_avail().y - imgui.get_text_line_height_with_spacing())
        flags = implot.Flags_.no_title | implot.Flags_.no_legend | implot.Flags_.no_menus | implot.Flags_.no_box_select | implot.Flags_.no_mouse_text
        if height >= MIN_EQUAL_ROWS:
            flags |= implot.Flags_.equal
        hovered = None
        with plot_style():
            ## NOTE: while drawing, a drag places corners and a quick second click must not fit the axes
            buttons = implot.get_input_map()
            pan, fit = buttons.pan, buttons.fit
            if self.scan_points is not None:
                buttons.pan = buttons.fit = imgui.MouseButton_.middle.value
            if implot.begin_plot("##scan", size, flags):
                axis = implot.AxisFlags_.no_decorations
                implot.setup_axes("", "", axis, axis)
                if self._scan_fit:
                    ## NOTE: with equal axes implot would cut the longer side to the panel's shape
                    room = imgui.get_content_region_avail().x / max(size.y, 1.0)
                    pad_x = max(height * room - width, 0) / 2 if height >= MIN_EQUAL_ROWS else 0
                    pad_y = max(width / room - height, 0) / 2 if height >= MIN_EQUAL_ROWS else 0
                    implot.setup_axes_limits(-pad_x, width + pad_x, -pad_y, height + pad_y, implot.Cond_.always)
                    self._scan_fit = False
                ## NOTE: uv (0, 0) lands on the plot's top left; rows grow with +y as on the Image panel
                implot.plot_image(
                    "##image",
                    imgui.ImTextureRef(self._scan_texture.texture_id()),
                    implot.Point(0, 0),
                    implot.Point(width, height),
                    imgui.ImVec2(0, 1),
                    imgui.ImVec2(1, 0),
                )
                self._draw_pair_lines()
                if implot.is_plot_hovered():
                    mouse = implot.get_plot_mouse_pos()
                    if self.scan_points is not None:
                        self._place_corners(mouse)
                    else:
                        hovered = self._drawn_at(mouse.x, mouse.y)
                self._draw_drawn(hovered)
                self._draw_corners()
                self.scan_rect = (*implot.get_plot_pos(), *implot.get_plot_size())
                implot.end_plot()
            buttons.pan, buttons.fit = pan, fit
        if hovered is not None:
            self._hovering.add(hovered.key)
            self._hovered_next = hovered.key
            imgui.set_tooltip(self._row_text(hovered))
            if imgui.is_mouse_released(0) and not self._dragged():
                self._toggle_row(hovered)
            if imgui.is_mouse_released(1):
                self._open_role_menu(hovered)
        self._draw_role_popup()
        imgui.text_disabled(self._scan_caption())

    def _scan_caption(self) -> str:
        if self.scan_note:
            return self.scan_note
        if self.scan_points is not None:
            return "enter or the first corner closes it"
        n = len(self._drawn_here())
        text = f"{n} drawn"
        if self._scan_shown[0] == "movie":
            _, _, _, first, frames = self._scan_shown
            fs = float(self._scan_arr.fs or 1.0)
            text += f", {first / fs:.3f} s, {frames} frame{'s' if frames != 1 else ''} averaged"
        return text

    def _dragged(self) -> bool:
        delta = imgui.get_io().mouse_drag_max_distance_sqr[0]
        return delta > FREEHAND_PX**2

    def _drawn_at(self, x: float, y: float):
        """The smallest drawn ROI holding the plot's point ``(x, y)``."""
        inside = [
            (np.ptp(p[:, 0]) * np.ptp(p[:, 1]), i, row)
            for i, row in enumerate(self._drawn_here())
            for p in [np.asarray(row.extra["polygon"]) + 0.5]
            if Outline(p).contains_point((x, y))
        ]
        return min(inside)[2] if inside else None

    def _draw_drawn(self, hovered) -> None:
        for row in self._drawn_here():
            ## NOTE: a drawn corner counts pixels from their centers, the plot from their edges
            x, y = np.vstack([row.extra["polygon"], row.extra["polygon"][:1]]).T + 0.5
            picked = row.key in self.picked
            color = self._outline_rgb(row)
            weight = 2.5 if picked or row is hovered or row.key in self.hovered_lines else 1.2
            line(f"##drawn{row.key}", y, x=x, color=color, weight=weight, legend=False)
            implot.push_style_color(implot.Col_.inlay_text, vec4(color))
            implot.plot_text(row.name, float(x[:-1].mean()), float(y.max()), imgui.ImVec2(0, -8))
            implot.pop_style_color()
        if self._pending_outline is not None:
            x, y = np.vstack([self._pending_outline, self._pending_outline[:1]]).T
            line("##pending", y, x=x, color=DRAWING_RGB, legend=False)

    def _draw_pair_lines(self) -> None:
        """A thin line from each spine drawn here to its shaft."""
        here = {r.key: r for r in self._drawn_here()}
        for spine, shaft in self.role_pairs():
            if spine.key in here and shaft.key in here:
                (x0, y0), (x1, y1) = (np.mean(r.extra["polygon"], axis=0) + 0.5 for r in (spine, shaft))
                line(f"##pair{spine.key}", np.array([y0, y1]), x=np.array([x0, x1]), color=NO_ROLE_RGB, weight=1.0, legend=False)

    def _place_corners(self, mouse) -> None:
        """A click places a corner, a drag traces them; the polygon closes at its first corner or when a trace ends."""
        points = self.scan_points
        at = implot.plot_to_pixels(mouse.x, mouse.y)
        if imgui.is_mouse_clicked(0):
            if len(points) >= 3:
                first = implot.plot_to_pixels(*points[0])
                if np.hypot(first.x - at.x, first.y - at.y) <= CLOSE_PX:
                    self._close_polygon()
                    return
            points.append((mouse.x, mouse.y))
        elif points and imgui.is_mouse_down(0) and self._dragged():
            last = implot.plot_to_pixels(*points[-1])
            if np.hypot(last.x - at.x, last.y - at.y) >= FREEHAND_PX:
                points.append((mouse.x, mouse.y))
                self._freehand = True
        elif self._freehand and imgui.is_mouse_released(0):
            self._freehand = False
            if len(points) >= 3:
                self._close_polygon()

    def _draw_corners(self) -> None:
        if not self.scan_points:
            return
        x, y = np.array(self.scan_points).T
        if implot.is_plot_hovered() and not self._freehand:
            mouse = implot.get_plot_mouse_pos()
            line("##drawing", np.r_[y, mouse.y], x=np.r_[x, mouse.x], color=DRAWING_RGB, legend=False)
        else:
            line("##drawing", y, x=x, color=DRAWING_RGB, legend=False)
        implot.plot_scatter("##first", x[:1].copy(), y[:1].copy(), implot.Spec(marker_fill_color=vec4(DRAWING_RGB)))

    def _scan_keys(self) -> None:
        """The polygon's own keys."""
        if imgui.is_key_pressed(imgui.Key.escape, False):
            self.scan_points = None
        elif imgui.is_key_pressed(imgui.Key.backspace) and self.scan_points:
            self.scan_points.pop()
        elif imgui.is_key_pressed(imgui.Key.enter, False) and len(self.scan_points) >= 3:
            self._close_polygon()

    def _close_polygon(self) -> None:
        points, self.scan_points, self._freehand = np.array(self.scan_points), [], False
        self.write(self.add_roi, points - 0.5)

    def add_roi(self, polygon: np.ndarray) -> None:
        """Save the polygon ``(x, y)`` (pixel centers) as a drawn ROI of the line or patch shown with the role picked, and read its trace."""
        height, width = self._scan_size()
        mask = np.zeros(self._scan_arr.shape[-2:], bool)
        mask[:height, :width] = fill_polygon(polygon, height, width)
        uid = add_drawn(self.path, self._scan_arr, polygon, mask, self._scan_z, self.channel, self.scan_role)
        self._pending_outline = polygon + 0.5
        self._pick_uids.add(uid)
        self.reload()

    def rename_roi(self, row, name: str) -> None:
        edit_drawn(self.path, self._scan_arr, row.uid, name=name)
        row.extra["note"] = name
        row.label = drawn_label(name, row.extra["class"], row.uid)

    def delete_roi(self, row) -> None:
        """Delete a drawn ROI, with its role, its pairs and its rejected events."""
        edit_drawn(self.path, self._scan_arr, row.uid, delete=True)
        self._forget_row(row)

    def _open_role_menu(self, row) -> None:
        self._menu_row, self._menu_name = row, (row.extra or {}).get("note", "")
        self._menu_open = True

    def _draw_role_popup(self) -> None:
        if self._menu_open:
            self._menu_open = False
            imgui.open_popup("##role_menu")
        if imgui.begin_popup("##role_menu"):
            self._draw_role_menu(self._menu_row)
            imgui.end_popup()

    def _draw_role_menu(self, row) -> None:
        """One row's role, the shaft of a spine and, for a drawn ROI, its name and Delete."""
        role = self._role(row)
        for key, choice in (("1", "spine"), ("2", "shaft"), ("0", "")):
            if imgui.menu_item(choice or "no role", key, role == choice)[0]:
                self.write(self.set_role, row, choice)
        shafts = [r for r in self.rows if self._role(r) == "shaft"]
        if role == "spine" and shafts and imgui.begin_menu("pair with"):
            picked = self.pairs.get(self.row_id(row), "")
            if imgui.menu_item("nearest shaft", "", not picked)[0]:
                self.write(self.set_pair, row, None)
            for shaft in shafts:
                if imgui.menu_item(f"{shaft.name}##{shaft.key}", "", picked == self.row_id(shaft))[0]:
                    self.write(self.set_pair, row, shaft)
            imgui.end_menu()
        if row.source != "drawn":
            return
        imgui.separator()
        imgui.set_next_item_width(hello_imgui.em_size(9))
        entered, self._menu_name = imgui.input_text_with_hint(
            "##name", "name", self._menu_name, imgui.InputTextFlags_.enter_returns_true
        )
        if entered:
            self.write(self.rename_roi, row, self._menu_name.strip())
            imgui.close_current_popup()
        if imgui.menu_item("Delete", "", False)[0]:
            self.write(self.delete_roi, row)
