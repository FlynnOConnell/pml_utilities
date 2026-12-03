"""
Menu bar and process status indicator.

This module contains the main menu bar and process status indicator.
"""

from __future__ import annotations

import webbrowser
from typing import Any

from imgui_bundle import icons_fontawesome as fa
from imgui_bundle import imgui, imgui_ctx

from mbo_utilities.gui._dialogs import start_open_prompt
from mbo_utilities.gui.widgets.pipelines.registration import can_register, open_registration
from mbo_utilities.gui.widgets.process_manager import get_process_manager
from mbo_utilities.gui.widgets.widget_toggles import draw_widgets_menu

_ICON_IDLE = fa.ICON_FA_CIRCLE
_ICON_RUNNING = fa.ICON_FA_SPINNER
_ICON_ERROR = fa.ICON_FA_EXCLAMATION_TRIANGLE
_ICON_CHECK = fa.ICON_FA_CHECK_CIRCLE


def draw_menu_bar(parent: Any):
    """Draw the menu row: the File / Widgets / Docs menus, then the process
    status and Metadata Viewer buttons. Drawn in the figure's top strip
    (``gui/_top_strip.py``), which spans the canvas's full width.
    """
    with imgui_ctx.begin_child(
        "menu",
        window_flags=imgui.WindowFlags_.menu_bar,
        child_flags=imgui.ChildFlags_.auto_resize_y
        | imgui.ChildFlags_.always_auto_resize,
    ):
        if imgui.begin_menu_bar():
            if imgui.begin_menu("File", True):
                if imgui.menu_item("Open File", "o", p_selected=False, enabled=True)[0]:
                    start_open_prompt(parent, "file")
                if imgui.menu_item(
                    "Open Folder", "Shift+O", p_selected=False, enabled=True
                )[0]:
                    start_open_prompt(parent, "folder")
                imgui.separator()
                if imgui.menu_item(
                    "Set Metadata", "Shift+M", p_selected=False, enabled=True
                )[0]:
                    parent._show_metadata_popup = True
                imgui.separator()
                can_save = parent.is_mbo_scan
                if parent.image_widget and parent.image_widget.data:
                    arr = parent.image_widget.data[0]
                    can_save = hasattr(arr, "_imwrite")
                if imgui.menu_item("Save as", "s", p_selected=False, enabled=can_save)[
                    0
                ]:
                    parent._saveas_popup_open = True
                if imgui.menu_item(
                    "Registration", "", p_selected=False, enabled=can_register(parent)
                )[0]:
                    open_registration(parent)
                imgui.separator()
                if imgui.menu_item("Options", "", p_selected=False, enabled=True)[0]:
                    parent._show_options_popup = True
                imgui.end_menu()
            draw_widgets_menu(parent)
            if imgui.begin_menu("Docs", True):
                if imgui.menu_item("Help", "h", p_selected=False, enabled=True)[0]:
                    parent._show_help_popup = True
                if imgui.menu_item("Keybinds", "k", p_selected=False, enabled=True)[0]:
                    parent._show_keybinds_popup = True
                imgui.separator()
                if imgui.menu_item("Online Docs", "", p_selected=False, enabled=True)[
                    0
                ]:
                    webbrowser.open(
                        "https://millerbrainobservatory.github.io/mbo_utilities/"
                    )
                imgui.end_menu()
            parent._clear_stale_progress()
            draw_process_status_indicator(parent, in_menu_bar=True)
            imgui.end_menu_bar()


_TRAILING_BUTTONS = (("Metadata Viewer", "(m)"), ("Help", "(h)"), ("Keybinds", "(k)"))


def _toggle_metadata_viewer(parent: Any) -> None:
    parent.show_metadata_viewer = not parent.show_metadata_viewer


def _open_help(parent: Any) -> None:
    parent._show_help_popup = True


def _open_keybinds(parent: Any) -> None:
    parent._show_keybinds_popup = not parent._show_keybinds_popup


def _status_cluster_width(status_text: str) -> float:
    """Width of the status button plus every button after it."""
    style = imgui.get_style()
    pad, gap = style.frame_padding.x * 2.0, style.item_spacing.x
    width = imgui.calc_text_size(status_text).x + pad
    for label, hint in _TRAILING_BUTTONS:
        width += gap + imgui.calc_text_size(label).x + pad
        width += gap + imgui.calc_text_size(hint).x
    return width


def _right_align(width: float) -> None:
    """Put the cursor so ``width`` of content ends at the row's right edge."""
    style = imgui.get_style()
    x = imgui.get_window_width() - width - style.item_spacing.x
    if x > imgui.get_cursor_pos_x():
        imgui.set_cursor_pos_x(x)


def draw_process_status_indicator(parent: Any, in_menu_bar: bool = False):
    """Draw the compact, colour-coded process status button and the Metadata
    Viewer button beside it.

    A menu bar already lays its items out in a row, and a ``same_line`` there
    puts the second button back on top of the first, so the caller says which
    it is.
    """
    pm = get_process_manager()
    pm.cleanup_finished()
    all_procs = pm.get_running()

    from mbo_utilities.gui.widgets.progress_bar import _get_active_progress_items

    progress_items = _get_active_progress_items(parent)

    all_procs = [*all_procs, *pm.get_jobs()]

    running_procs = [p for p in all_procs if p.is_alive()]
    completed_procs = [
        p for p in all_procs if not p.is_alive() and p.status == "completed"
    ]
    error_procs = [p for p in all_procs if not p.is_alive() and p.status == "error"]

    n_running = len(running_procs) + sum(
        1 for item in progress_items if not item.get("done")
    )
    n_completed = len(completed_procs)
    n_errors = len(error_procs)

    status_width_text = None  # NOTE: the widest label the button can show; a per-frame label change would otherwise move the click target
    if n_errors > 0:
        status_color = imgui.ImVec4(0.8, 0.2, 0.2, 1.0)
        status_text = f"{_ICON_ERROR} Error ({n_errors})"
    elif n_running > 0:
        status_color = imgui.ImVec4(0.85, 0.45, 0.0, 1.0)

        if progress_items:
            avg_progress = sum(item["progress"] for item in progress_items) / len(
                progress_items
            )
            status_text = (
                f"{_ICON_RUNNING} Running ({n_running}) {int(avg_progress * 100)}%"
            )
            status_width_text = f"{_ICON_RUNNING} Running ({n_running}) 100%"
        else:
            status_text = f"{_ICON_RUNNING} Running ({n_running})"
    elif n_completed > 0:
        status_color = imgui.ImVec4(0.15, 0.55, 0.15, 1.0)
        task_word = "task" if n_completed == 1 else "tasks"
        status_text = f"{_ICON_CHECK} Completed {n_completed} {task_word}"
    else:
        status_color = imgui.ImVec4(0.15, 0.55, 0.15, 1.0)
        status_text = f"{_ICON_IDLE} Console: Idle"

    imgui.push_style_var(imgui.StyleVar_.frame_rounding, 5.0)

    _right_align(_status_cluster_width(status_width_text or status_text))

    imgui.push_style_color(imgui.Col_.button, status_color)
    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(1, 1, 1, 1))

    hover_col = imgui.ImVec4(
        min(status_color.x + 0.1, 1.0),
        min(status_color.y + 0.1, 1.0),
        min(status_color.z + 0.1, 1.0),
        status_color.w,
    )
    imgui.push_style_color(imgui.Col_.button_hovered, hover_col)
    imgui.push_style_color(imgui.Col_.button_active, status_color)

    if status_width_text is not None:
        pad = imgui.get_style().frame_padding.x
        btn_w = imgui.calc_text_size(status_width_text).x + pad * 2.0
        clicked = imgui.button(
            status_text + "##process_status", imgui.ImVec2(btn_w, 0.0)
        )
    else:
        clicked = imgui.button(status_text + "##process_status")
    if clicked:
        if parent._process_console_open:
            parent._process_console_open = False
        else:
            parent._show_process_console = True

    imgui.pop_style_color(4)

    if imgui.is_item_hovered():
        imgui.set_mouse_cursor(imgui.MouseCursor_.hand)

    if not in_menu_bar:
        imgui.same_line()
    imgui.push_style_color(imgui.Col_.button, imgui.ImVec4(0.2, 0.2, 0.2, 1.0))
    imgui.push_style_color(imgui.Col_.button_hovered, imgui.ImVec4(0.3, 0.3, 0.3, 1.0))
    imgui.push_style_color(
        imgui.Col_.button_active, imgui.ImVec4(0.15, 0.15, 0.15, 1.0)
    )
    imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.9, 0.9, 0.9, 1.0))

    actions = (_toggle_metadata_viewer, _open_help, _open_keybinds)
    for i, ((label, hint), action) in enumerate(zip(_TRAILING_BUTTONS, actions)):
        if i and not in_menu_bar:
            imgui.same_line()
        if imgui.button(label):
            action(parent)
        if not in_menu_bar:
            imgui.same_line(0, 2)
        imgui.align_text_to_frame_padding()
        imgui.text_disabled(hint)

    imgui.pop_style_color(4)
    imgui.pop_style_var()


def _roi_keybinds(parent: Any) -> list[tuple[str, str | None]]:
    """The ROI tool's keys as one more section, when that widget is on.

    The tool used to carry its own Help and Keys buttons; one app has one
    of each, so its keys live here and its guide is a tab in the help
    viewer.
    """
    roi = parent.manual_roi
    if roi is None:
        return []
    from mbo_utilities.gui.manual_roi import KEYBINDS

    return [("", ""), ("ROI Labeling", None), *KEYBINDS]


def draw_keybinds_popup(parent: Any):
    """Draw the keybinds cheatsheet popup.

    `_show_keybinds_popup` is the desired state: True = should be open,
    False = should be closed. The 'k' shortcut flips it.
    """
    if parent._show_keybinds_popup and not parent._keybinds_popup_actually_open:
        parent._keybinds_sizer.before_open()
        imgui.open_popup("Keybinds")
        parent._keybinds_popup_actually_open = True

    imgui.set_next_window_size(imgui.ImVec2(320, 380), imgui.Cond_.first_use_ever)
    popup_open = imgui.begin_popup_modal(
        "Keybinds", flags=imgui.WindowFlags_.no_saved_settings
    )[0]
    if popup_open:
        if not parent._show_keybinds_popup:
            imgui.close_current_popup()
            parent._keybinds_popup_actually_open = False
        imgui.text_colored(imgui.ImVec4(0.8, 0.8, 0.2, 1.0), "Keyboard Shortcuts")
        imgui.separator()
        imgui.dummy(imgui.ImVec2(0, 5))

        keybinds = [
            ("Navigation", None),
            ("\u2190 / \u2192", "Previous / Next frame (T)"),
            ("\u2191 / \u2193", "Previous / Next z-plane (Z)"),
            ("Shift + \u2190/\u2192", "Jump 10 frames (T)"),
            ("Shift + \u2191/\u2193", "Jump 10 z-planes (Z)"),
            ("", ""),
            ("File", None),
            ("o", "Open file"),
            ("Shift + O", "Open folder"),
            ("Shift + M", "Set metadata"),
            ("s", "Save as"),
            ("Shift + P", "Pipeline for the shown recording, in a window"),
            ("", ""),
            ("View", None),
            ("m", "Toggle metadata viewer"),
            ("Shift + L", "Focus metadata search (when viewer open)"),
            ("p / Enter", "Toggle side panel"),
            ("Space", "Play / pause"),
            ("v", "Reset vmin/vmax"),
            ("c", "Toggle fix scan-phase"),
            ("Shift + C", "Toggle sub-pixel scan-phase"),
            ("", ""),
            ("Help", None),
            ("h", "Open help"),
            ("k", "Open/close this popup"),
        ]
        keybinds += _roi_keybinds(parent)

        table_flags = (
            imgui.TableFlags_.sizing_fixed_fit | imgui.TableFlags_.no_borders_in_body
        )
        if imgui.begin_table("keybinds_table", 2, table_flags):
            imgui.table_setup_column("key", imgui.TableColumnFlags_.width_fixed, 110)
            imgui.table_setup_column("desc", imgui.TableColumnFlags_.width_stretch)

            for key, desc in keybinds:
                if desc is None:
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.dummy(imgui.ImVec2(0, 3))
                    imgui.text_colored(imgui.ImVec4(0.6, 0.8, 1.0, 1.0), key)
                    imgui.table_next_column()
                elif key == "":
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.table_next_column()
                else:
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.text_colored(imgui.ImVec4(0.9, 0.9, 0.5, 1.0), key)
                    imgui.table_next_column()
                    imgui.text(desc)

            imgui.end_table()

        imgui.dummy(imgui.ImVec2(0, 10))
        if imgui.button("Close", imgui.ImVec2(80, 0)):
            imgui.close_current_popup()
            parent._show_keybinds_popup = False
            parent._keybinds_popup_actually_open = False

        imgui.end_popup()
    else:
        parent._keybinds_popup_actually_open = False
        parent._show_keybinds_popup = False
