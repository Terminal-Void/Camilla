"""Cross-platform CJK font resolution and clean dark medical monitor theme."""

from __future__ import annotations

from pathlib import Path
import platform
from typing import Optional

import dearpygui.dearpygui as dpg


def resolve_cjk_font_path(project_root: Optional[Path] = None) -> Optional[Path]:
    """Locate a valid CJK font across project assets, macOS, Windows, and Linux."""
    candidates: list[Path] = []
    if project_root is not None:
        fonts_dir = project_root / "assets" / "fonts"
        if fonts_dir.is_dir():
            candidates.extend(sorted(fonts_dir.glob("*.tt[fc]")))
            candidates.extend(sorted(fonts_dir.glob("*.otf")))

    system = platform.system()
    if system == "Darwin":
        candidates.extend(
            [
                Path("/System/Library/Fonts/STHeiti Medium.ttc"),
                Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
                Path("/System/Library/Fonts/PingFang.ttc"),
                Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
            ]
        )
    elif system == "Windows":
        candidates.extend(
            [
                Path("C:/Windows/Fonts/msyh.ttc"),
                Path("C:/Windows/Fonts/msyh.ttf"),
                Path("C:/Windows/Fonts/simhei.ttf"),
                Path("C:/Windows/Fonts/simsun.ttc"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
                Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
                Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
            ]
        )

    for path in candidates:
        if path.is_file():
            return path
    return None


def setup_fonts_and_theme(project_root: Optional[Path] = None) -> dict[str, int | str]:
    """Bind cross-platform CJK fonts and apply a clean dark monitor theme."""
    fonts: dict[str, int | str] = {}
    font_path = resolve_cjk_font_path(project_root)
    if font_path is not None:
        with dpg.font_registry():
            default_font = dpg.add_font(str(font_path), 16)
            header_font = dpg.add_font(str(font_path), 20)
        dpg.bind_font(default_font)
        fonts["default"] = default_font
        fonts["header"] = header_font

    with dpg.theme() as global_theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (16, 20, 27, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (23, 29, 38, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (33, 41, 54, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (45, 56, 74, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (55, 70, 92, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Button, (38, 54, 74, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (52, 76, 104, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (35, 118, 108, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Tab, (28, 36, 48, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TabHovered, (48, 68, 92, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TabActive, (38, 86, 104, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (46, 58, 74, 180))
            dpg.add_theme_color(dpg.mvPlotCol_PlotBg, (14, 18, 24, 255), category=dpg.mvThemeCat_Plots)

            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 12, 10)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 8)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 6)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 8, 5)

    dpg.bind_theme(global_theme)
    return fonts


def create_line_theme(rgba: tuple[int, int, int, int], weight: float = 2.0) -> int | str:
    """Create a DearPyGui plot line theme with specific RGBA color and stroke thickness."""
    with dpg.theme() as line_theme:
        with dpg.theme_component(dpg.mvLineSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, rgba, category=dpg.mvThemeCat_Plots)
            dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, weight, category=dpg.mvThemeCat_Plots)
    return line_theme
