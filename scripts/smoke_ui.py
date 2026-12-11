"""Reproducible DearPyGui UI render & grid-resize smoke verification script.

Run with:
    uv run python scripts/smoke_ui.py
"""

from __future__ import annotations

from pathlib import Path
import time

import dearpygui.dearpygui as dpg

from camilla.domain import SourceMode
from camilla.session import WorkbenchController
from camilla.ui.app import CamillaDesktopApp
from camilla.ui.theme import setup_fonts_and_theme


def main() -> None:
    ctrl = WorkbenchController(initial_source=SourceMode.PHANTOM)
    app = CamillaDesktopApp(ctrl)

    dpg.create_context()
    fonts = setup_fonts_and_theme(Path(__file__).resolve().parents[1])
    app._register_textures()
    app._register_line_themes()
    app._build_layout(fonts)

    dpg.create_viewport(title="Camilla UI Smoke Check", width=1360, height=830)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("primary_win", True)

    assert ctrl.start(allow_model_download=False) is True
    frames = 0
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.5:
            app._refresh_frame_and_plots()
            dpg.render_dearpygui_frame()
            frames += 1

        # Exercise live grid resize (8x8 -> 12x12) during rendering
        ctrl.set_grid_size(12)
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < 0.8:
            app._refresh_frame_and_plots()
            dpg.render_dearpygui_frame()
            frames += 1
    finally:
        assert ctrl.stop() is True
        dpg.destroy_context()

    print(f"UI smoke passed: rendered {frames} frames cleanly across 8x8 -> 12x12 resize.")


if __name__ == "__main__":
    main()
