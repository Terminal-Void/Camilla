"""Camilla: Spatial Skin Microcirculation & Multi-Region rPPG Monitor."""

from __future__ import annotations

import argparse

from camilla.domain.models import SourceMode
from camilla.session.controller import WorkbenchController
from camilla.ui.app import CamillaDesktopApp


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="camilla",
        description="Camilla 空间光学皮肤微循环与多分区脉搏波监测系统",
    )
    parser.add_argument(
        "--phantom",
        action="store_true",
        help="启动时直接使用内置生物物理数字皮肤体模源（无需硬件摄像头）",
    )
    args = parser.parse_args()

    initial_source = SourceMode.PHANTOM if args.phantom else SourceMode.WEBCAM
    controller = WorkbenchController(initial_source=initial_source)
    app = CamillaDesktopApp(controller=controller)
    app.run()


__all__ = ["main"]
