"""The browser page opened or used last controls a served canvas."""

import pytest

pytest.importorskip("uvicorn")

from mbo_utilities.gui.canvas_server import BrowserCanvas


def resize(width, height):
    return {"type": "resize", "pwidth": width, "pheight": height, "ratio": 1.0, "timestamp": 0.0}


def test_the_page_used_last_sets_the_size_and_gets_the_input():
    canvas = BrowserCanvas(size=(640, 480))
    clicks = []
    canvas.add_event_handler(clicks.append, "pointer_down")
    click = {"type": "pointer_down", "x": 1, "y": 1, "button": 1, "buttons": [1], "modifiers": [], "timestamp": 0.0}

    canvas._on_event({"type": "_clients_change", "ids": [1]}, 0)
    canvas._on_event(resize(800, 600), 1)
    # the full screen page opens while the first stays open
    canvas._on_event({"type": "_clients_change", "ids": [1, 2]}, 0)
    canvas._on_event(resize(1920, 1080), 2)
    assert canvas.get_physical_size() == (1920, 1080)
    # a resize of the page nobody uses changes nothing
    canvas._on_event(resize(700, 500), 1)
    assert canvas.get_physical_size() == (1920, 1080)
    canvas._on_event(dict(click), 1)
    assert canvas.get_physical_size() == (700, 500)
    canvas._on_event(dict(click), 2)
    assert canvas.get_physical_size() == (1920, 1080)
    canvas._process_events()
    assert len(clicks) == 2
    canvas._on_event({"type": "_clients_change", "ids": [1]}, 0)
    assert canvas.get_physical_size() == (700, 500)
    canvas._on_event({"type": "_clients_change", "ids": []}, 0)
    canvas.close()
