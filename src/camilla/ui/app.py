"""Clean, focused DearPyGui desktop monitor interface for Camilla."""

from __future__ import annotations

from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np

from camilla.domain.models import (
    BANDS,
    CHANNEL_PALETTE_RGBA,
    DetectorMode,
    ExtractorKind,
    HeatmapLayer,
    SourceMode,
)
from camilla.session.controller import WorkbenchController
from camilla.ui.theme import create_line_theme, setup_fonts_and_theme


SOURCE_LABELS = {
    "摄像头采集": SourceMode.WEBCAM,
    "数字体模(测试)": SourceMode.PHANTOM,
}

DETECTOR_LABELS = {
    "自动识别 (人脸/手部/皮肤)": DetectorMode.AUTO,
    "仅人脸解剖区": DetectorMode.FACE,
    "手部 / 局部皮肤": DetectorMode.HAND_SKIN,
    "手动中心框 (ROI)": DetectorMode.CUSTOM_ROI,
}

LAYER_LABELS = {
    "绿光调制 AC/DC (‰)": HeatmapLayer.PERFUSION,
    "相对光学相位偏移 (ms)": HeatmapLayer.PHASE_LAG,
    "信号质量 / TS-CAN 相对权重": HeatmapLayer.QUALITY,
}

EXTRACTOR_LABELS = {
    "POS 正交肤色投影": ExtractorKind.POS,
    "CHROM 色度差分": ExtractorKind.CHROM,
}


class CamillaDesktopApp:
    """Manages the DearPyGui viewport, 60 FPS scrolling strip charts, and controls."""

    MAX_CHANNELS = len(CHANNEL_PALETTE_RGBA)
    BVP_WINDOW_SEC = 8.0
    BAND_WINDOW_SEC = 10.0

    def __init__(self, controller: WorkbenchController) -> None:
        self.controller = controller
        self._stacked_leads = True
        self._show_global_ref = False
        self._channel_themes: list[int | str] = []
        self._band_focus_idx = 0
        self._camera_map: dict[str, int] = {}

    def run(self) -> None:
        dpg.create_context()
        project_root = Path(__file__).resolve().parents[3]
        fonts = setup_fonts_and_theme(project_root)

        self._register_textures()
        self._register_line_themes()
        self._build_layout(fonts)

        dpg.create_viewport(
            title="Camilla - 空间皮肤微循环与多分区脉搏波监测仪",
            width=1360,
            height=830,
            min_width=1140,
            min_height=730,
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("primary_win", True)

        self.controller.start()
        if self.controller.source_mode == SourceMode.PHANTOM:
            dpg.set_value("combo_source", "数字体模(测试)")

        try:
            while dpg.is_dearpygui_running():
                self._refresh_frame_and_plots()
                dpg.render_dearpygui_frame()
        finally:
            self.controller.stop()
            dpg.destroy_context()

    def _register_textures(self) -> None:
        init_frame = self.controller.get_frame_rgba().reshape(-1)
        with dpg.texture_registry(show=False):
            dpg.add_raw_texture(
                width=WorkbenchController.FRAME_W,
                height=WorkbenchController.FRAME_H,
                default_value=init_frame,
                format=dpg.mvFormat_Float_rgba,
                tag="video_tex",
            )

    def _register_line_themes(self) -> None:
        self._channel_themes = [create_line_theme(rgba, weight=2.1) for rgba in CHANNEL_PALETTE_RGBA]
        self._ref_theme = create_line_theme((180, 195, 210, 175), weight=1.6)
        self._tscan_theme = create_line_theme((230, 145, 255, 235), weight=2.0)
        self._resp_theme = create_line_theme((82, 196, 255, 235), weight=2.0)
        self._mayer_theme = create_line_theme((255, 188, 76, 230), weight=1.9)

    def _rebuild_camera_items(self, refresh: bool = False) -> list[str]:
        cams = self.controller.list_cameras(refresh=refresh)
        self._camera_map = {c.display_label: c.index for c in cams}
        # Ensure at least indices 0..2 are reachable even if OS groups Continuity/Virtual cameras differently
        known_indices = {c.index for c in cams}
        for fallback_idx in range(3):
            if fallback_idx not in known_indices:
                lbl = f"#{fallback_idx}: 备用设备 {fallback_idx}"
                self._camera_map[lbl] = fallback_idx
        return list(self._camera_map.keys())

    def _build_layout(self, fonts: dict[str, int | str]) -> None:
        cam_items = self._rebuild_camera_items(refresh=False)
        default_cam_label = cam_items[0] if cam_items else "#0: 默认摄像头"

        with dpg.window(tag="primary_win"):
            # ---- Top Vital & Target Summary Bar ----
            with dpg.child_window(height=54, border=True):
                with dpg.group(horizontal=True):
                    title_id = dpg.add_text("Camilla 微循环监测", color=(110, 235, 195))
                    if "header" in fonts:
                        dpg.bind_item_font(title_id, fonts["header"])
                    dpg.add_spacer(width=14)
                    dpg.add_text("目标: 初始化中...", tag="txt_target", color=(190, 205, 220))
                    dpg.add_spacer(width=18)
                    dpg.add_text("心率: --.- BPM", tag="txt_bpm", color=(0, 235, 180))
                    dpg.add_spacer(width=14)
                    dpg.add_text("呼吸: --.- RPM", tag="txt_rpm", color=(95, 195, 255))
                    dpg.add_spacer(width=14)
                    dpg.add_text("空间同步 PLV: --", tag="txt_plv", color=(255, 208, 100))
                    dpg.add_spacer(width=18)
                    dpg.add_button(label="导出 CSV 数据", callback=self._on_export_csv, width=116)
                    dpg.add_text("", tag="txt_export_msg", color=(145, 215, 165))

            # ---- Main Two-Column Body ----
            with dpg.group(horizontal=True):
                # Left Column: Video Grid + Concise Controls
                with dpg.child_window(width=666, border=True):
                    with dpg.drawlist(
                        width=WorkbenchController.FRAME_W,
                        height=WorkbenchController.FRAME_H,
                        tag="video_canvas",
                    ):
                        dpg.draw_image(
                            "video_tex",
                            pmin=(0, 0),
                            pmax=(WorkbenchController.FRAME_W, WorkbenchController.FRAME_H),
                        )

                    with dpg.handler_registry(tag="canvas_click_reg"):
                        dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Left, callback=self._on_canvas_clicked)

                    dpg.add_text(
                        "提示: 左键点击画面网格增删监测分区；勾选「合并入当前分区」可将多格组合成一个区域。",
                        color=(145, 162, 182),
                    )
                    dpg.add_separator()

                    # Row 1: Input Source + Camera Device Selector + Refresh
                    with dpg.group(horizontal=True):
                        dpg.add_text("源:")
                        dpg.add_combo(
                            list(SOURCE_LABELS.keys()),
                            default_value="摄像头采集",
                            width=125,
                            tag="combo_source",
                            callback=self._on_source_changed,
                        )
                        dpg.add_text("设备:")
                        dpg.add_combo(
                            cam_items,
                            default_value=default_cam_label,
                            width=225,
                            tag="combo_camera",
                            callback=self._on_camera_selected,
                        )
                        dpg.add_button(label="刷新", width=52, callback=self._on_refresh_cameras)
                        dpg.add_text("网格:")
                        dpg.add_combo(
                            ["6x6", "8x8", "10x10", "12x12"],
                            default_value="8x8",
                            width=78,
                            callback=self._on_grid_size_changed,
                        )

                    # Row 2: Target Recognition + Spatial Layer + Opacity
                    with dpg.group(horizontal=True):
                        dpg.add_text("识别:")
                        dpg.add_combo(
                            list(DETECTOR_LABELS.keys()),
                            default_value="自动识别 (人脸/手部/皮肤)",
                            width=190,
                            callback=lambda _, val: self.controller.set_detector_mode(DETECTOR_LABELS[val]),
                        )
                        dpg.add_text("图层:")
                        dpg.add_combo(
                            list(LAYER_LABELS.keys()),
                            default_value="绿光调制 AC/DC (‰)",
                            width=175,
                            callback=lambda _, val: self.controller.set_heatmap_layer(LAYER_LABELS[val]),
                        )
                        dpg.add_text("透明度:")
                        dpg.add_slider_float(
                            default_value=0.42,
                            min_value=0.0,
                            max_value=0.80,
                            width=115,
                            format="%.2f",
                            callback=lambda _, val: self.controller.set_heatmap_opacity(val),
                        )

                    # Row 3: Extraction Algorithm + Partition Grouping + Optional TS-CAN
                    with dpg.group(horizontal=True):
                        dpg.add_text("算法:")
                        dpg.add_combo(
                            list(EXTRACTOR_LABELS.keys()),
                            default_value="POS 正交肤色投影",
                            width=150,
                            callback=lambda _, val: self.controller.set_extractor_kind(EXTRACTOR_LABELS[val]),
                        )
                        dpg.add_checkbox(
                            label="合并入当前分区",
                            default_value=False,
                            callback=lambda _, val: self.controller.set_merge_selection_mode(bool(val)),
                        )
                        dpg.add_button(label="清空分区", width=76, callback=lambda: self.controller.clear_channels())
                        dpg.add_checkbox(
                            label="TS-CAN 深度参考",
                            default_value=False,
                            callback=lambda _, val: self.controller.set_toolbox_enabled(bool(val)),
                        )
                        dpg.add_text("", tag="txt_tscan_status", color=(205, 155, 245))
                    dpg.add_text("", tag="txt_source_msg", color=(255, 170, 110))

                # Right Column: Multi-Region Smooth-Scrolling Monitor & Metrics
                with dpg.child_window(border=True):
                    with dpg.group(horizontal=True):
                        dpg.add_text("选定分区实时特征", color=(150, 215, 250))
                        dpg.add_spacer(width=18)
                        dpg.add_checkbox(
                            label="多导联分道显示",
                            default_value=True,
                            callback=lambda _, v: setattr(self, "_stacked_leads", bool(v)),
                        )
                        dpg.add_checkbox(
                            label="叠加全局参考波",
                            default_value=False,
                            callback=lambda _, v: setattr(self, "_show_global_ref", bool(v)),
                        )

                    with dpg.table(
                        header_row=True,
                        borders_innerH=True,
                        borders_outerH=True,
                        borders_innerV=True,
                        row_background=True,
                        height=115,
                    ):
                        dpg.add_table_column(label="分区通道", init_width_or_weight=1.6)
                        dpg.add_table_column(label="心率 (BPM)", init_width_or_weight=0.9)
                        dpg.add_table_column(label="绿光 AC/DC (‰)", init_width_or_weight=1.1)
                        dpg.add_table_column(label="相对光学相位偏移", init_width_or_weight=1.1)
                        dpg.add_table_column(label="留一同步 PLV / SNR", init_width_or_weight=1.3)

                        for idx in range(self.MAX_CHANNELS):
                            rgba = CHANNEL_PALETTE_RGBA[idx]
                            with dpg.table_row(tag=f"ch_row_{idx}", show=False):
                                dpg.add_text("--", tag=f"ch_cell_name_{idx}", color=rgba[:3])
                                dpg.add_text("--", tag=f"ch_cell_bpm_{idx}")
                                dpg.add_text("--", tag=f"ch_cell_pi_{idx}")
                                dpg.add_text("--", tag=f"ch_cell_lag_{idx}")
                                dpg.add_text("--", tag=f"ch_cell_qual_{idx}")

                    # Upper Main Plot: 60 FPS Smooth-Scrolling Multi-Region BVP Strip Chart
                    with dpg.plot(label="多分区实时脉搏波 (匀速平移监护示波器)", height=320, width=-1):
                        dpg.add_plot_legend()
                        dpg.add_plot_axis(dpg.mvXAxis, label="时间 (s)", tag="bvp_x_axis")
                        with dpg.plot_axis(dpg.mvYAxis, label="相对搏动幅值", tag="bvp_y_axis"):
                            for idx in range(self.MAX_CHANNELS):
                                s_tag = f"series_ch_{idx}"
                                dpg.add_line_series([], [], label=f"CH-{idx + 1}", tag=s_tag, show=False)
                                dpg.bind_item_theme(s_tag, self._channel_themes[idx])

                            dpg.add_line_series([], [], label="全局参考", tag="series_global_ref", show=False)
                            dpg.bind_item_theme("series_global_ref", self._ref_theme)

                            dpg.add_line_series([], [], label="TS-CAN (Deep)", tag="series_tscan", show=False)
                            dpg.bind_item_theme("series_tscan", self._tscan_theme)

                    # Lower Secondary Tabs: Smooth-Scrolling Multi-Band & Welch PSD
                    with dpg.tab_bar():
                        with dpg.tab(label="多频段节律拆解 (心搏 / 呼吸 / 血管波)"):
                            with dpg.group(horizontal=True):
                                dpg.add_text("焦点分区:", color=(160, 178, 196))
                                dpg.add_combo(
                                    ["CH-1"],
                                    default_value="CH-1",
                                    width=150,
                                    tag="combo_band_channel",
                                    callback=self._on_band_channel_selected,
                                )
                            with dpg.plot(height=-1, width=-1):
                                dpg.add_plot_legend()
                                dpg.add_plot_axis(dpg.mvXAxis, label="时间 (s)", tag="band_x_axis")
                                with dpg.plot_axis(dpg.mvYAxis, label="分道归一化幅值", tag="band_y_axis"):
                                    dpg.add_line_series([], [], label="心搏波 (0.7-3.2 Hz)", tag="series_band_cardiac")
                                    dpg.bind_item_theme("series_band_cardiac", self._channel_themes[0])
                                    dpg.add_line_series([], [], label="呼吸调制波 (预热中)", tag="series_band_resp", show=False)
                                    dpg.bind_item_theme("series_band_resp", self._resp_theme)
                                    dpg.add_line_series([], [], label="低频血管趋势 (预热中)", tag="series_band_mayer", show=False)
                                    dpg.bind_item_theme("series_band_mayer", self._mayer_theme)

                        with dpg.tab(label="功率谱密度 (Welch PSD)"):
                            with dpg.plot(height=-1, width=-1):
                                dpg.add_plot_legend()
                                dpg.add_plot_axis(dpg.mvXAxis, label="频率 (Hz) [1 Hz = 60 BPM]", tag="psd_x_axis")
                                with dpg.plot_axis(dpg.mvYAxis, label="相对功率", tag="psd_y_axis"):
                                    for idx in range(self.MAX_CHANNELS):
                                        p_tag = f"series_psd_{idx}"
                                        dpg.add_line_series([], [], label=f"CH-{idx + 1}", tag=p_tag, show=False)
                                        dpg.bind_item_theme(p_tag, self._channel_themes[idx])

    # ---- UI Event Handlers ----

    def _on_source_changed(self, sender, val: str) -> None:
        self.controller.set_source_mode(SOURCE_LABELS[val])

    def _on_camera_selected(self, sender, val: str) -> None:
        self.controller.select_camera(self._camera_map.get(val, 0))
        dpg.set_value("combo_source", "摄像头采集")

    def _on_refresh_cameras(self) -> None:
        items = self._rebuild_camera_items(refresh=True)
        dpg.configure_item("combo_camera", items=items)
        for lbl, idx in self._camera_map.items():
            if idx == self.controller.camera_index:
                dpg.set_value("combo_camera", lbl)
                break

    def _on_canvas_clicked(self, sender=None, app_data=None) -> None:
        # Global mouse handler + hover test is more reliable than an item handler on a drawlist.
        if not dpg.is_item_hovered("video_canvas"):
            return
        mx, my = dpg.get_mouse_pos(local=False)
        rx, ry = dpg.get_item_rect_min("video_canvas")
        self.controller.handle_canvas_click(mx - rx, my - ry)

    def _on_grid_size_changed(self, sender, val: str) -> None:
        self.controller.set_grid_size(int(val.split("x")[0]))

    def _on_band_channel_selected(self, sender, val: str) -> None:
        if val.startswith("CH-"):
            try:
                self._band_focus_idx = max(0, int(val.split("-")[1]) - 1)
            except ValueError:
                self._band_focus_idx = 0

    def _on_export_csv(self) -> None:
        res = self.controller.export_current_csv()
        if res is None:
            dpg.set_value("txt_export_msg", "信号尚未就绪")
        else:
            wave_path, _ = res
            dpg.set_value("txt_export_msg", f"已导出: exports/{wave_path.name}")

    # ---- 60 FPS Render Loop ----

    def _sync_source_widgets(self) -> None:
        """Reflect the *actual* source state (camera open happens on the capture thread)."""
        if not self.controller.source_pending:
            actual = "摄像头采集" if self.controller.source_mode == SourceMode.WEBCAM else "数字体模(测试)"
            if dpg.get_value("combo_source") != actual:
                dpg.set_value("combo_source", actual)
        msg = self.controller.source_message
        if self.controller.source_pending:
            msg = "正在切换视频源..."
        dpg.set_value("txt_source_msg", msg)

    def _refresh_frame_and_plots(self) -> None:
        # 1. Live Video Texture
        rgba = self.controller.get_frame_rgba()
        dpg.set_value("video_tex", rgba.reshape(-1))

        # 2. 60 FPS Smooth-Scrolling Causal Waveform Traces (Fixed X-Axis Sweep)
        channels, stream_bundle = self.controller.get_scrolling_traces(
            focus_channel_idx=self._band_focus_idx,
            bvp_window_sec=self.BVP_WINDOW_SEC,
            band_window_sec=self.BAND_WINDOW_SEC,
        )
        n_ch = len(channels)
        lead_spacing = 3.6

        dpg.set_axis_limits("bvp_x_axis", -self.BVP_WINDOW_SEC, 0.0)
        dpg.set_axis_limits("band_x_axis", -self.BAND_WINDOW_SEC, 0.0)

        if stream_bundle is not None:
            for idx in range(self.MAX_CHANNELS):
                s_tag = f"series_ch_{idx}"
                if idx < n_ch and channels[idx].channel_id in stream_bundle.channel_traces:
                    ch = channels[idx]
                    tx, ty = stream_bundle.channel_traces[ch.channel_id]
                    offset = (n_ch - 1 - idx) * lead_spacing if self._stacked_leads else 0.0
                    dpg.set_value(s_tag, [tx.tolist(), (ty + offset).tolist()])
                    dpg.configure_item(s_tag, label=ch.label, show=True)
                else:
                    dpg.configure_item(s_tag, show=False)

            extra_offset = -lead_spacing if (self._stacked_leads and n_ch > 0) else 0.0
            if self._show_global_ref:
                gx, gy = stream_bundle.global_trace
                dpg.set_value("series_global_ref", [gx.tolist(), (gy + extra_offset).tolist()])
                dpg.configure_item("series_global_ref", show=True)
            else:
                dpg.configure_item("series_global_ref", show=False)

            if stream_bundle.focus_bands is not None:
                bt, bc, br, bm = stream_bundle.focus_bands
                dpg.set_value("series_band_cardiac", [bt.tolist(), (bc + 3.4).tolist()])
                if stream_bundle.resp_ready and len(br) == len(bt):
                    dpg.set_value("series_band_resp", [bt.tolist(), br.tolist()])
                    dpg.configure_item("series_band_resp", label="呼吸调制波 (0.15-0.45 Hz)", show=True)
                else:
                    dpg.configure_item(
                        "series_band_resp",
                        label=f"呼吸调制波 (预热 {stream_bundle.elapsed_sec:.0f}/{BANDS.min_resp_sec:.0f}s)",
                        show=False,
                    )
                if stream_bundle.mayer_ready and len(bm) == len(bt):
                    dpg.set_value("series_band_mayer", [bt.tolist(), (bm - 3.4).tolist()])
                    dpg.configure_item("series_band_mayer", label="低频趋势 (0.05-0.15 Hz 探索性)", show=True)
                else:
                    dpg.configure_item(
                        "series_band_mayer",
                        label=f"低频趋势 (预热 {stream_bundle.elapsed_sec:.0f}/{BANDS.min_mayer_sec:.0f}s)",
                        show=False,
                    )
                dpg.set_axis_limits("band_y_axis", -6.6, 6.6)
            else:
                for tag in ("series_band_cardiac", "series_band_resp", "series_band_mayer"):
                    dpg.set_value(tag, [[], []])
                    dpg.configure_item(tag, show=False)
        else:
            for idx in range(self.MAX_CHANNELS):
                dpg.configure_item(f"series_ch_{idx}", show=False)
            dpg.configure_item("series_global_ref", show=False)
            for tag in ("series_band_cardiac", "series_band_resp", "series_band_mayer"):
                dpg.set_value(tag, [[], []])
                dpg.configure_item(tag, show=False)

        # 3. 10 Hz Quantitative Analytics Snapshot (Header, Table, PSD, TS-CAN)
        self._sync_source_widgets()
        snap = self.controller.get_snapshot()
        tb_active = bool(snap and snap.toolbox.enabled and snap.toolbox.is_ready and len(snap.toolbox.bvp_wave) > 0)

        if self._stacked_leads:
            n_extra = int(self._show_global_ref) + int(tb_active)
            low_y = -n_extra * lead_spacing - 2.9
            high_y = max(0, n_ch - 1) * lead_spacing + 2.9
            dpg.set_axis_limits("bvp_y_axis", low_y, high_y)
        else:
            dpg.set_axis_limits("bvp_y_axis", -3.4, 3.4)

        if snap is None:
            # Subject lost / warming up: clear stale numbers instead of freezing the last values.
            dpg.set_value("txt_target", "目标: 等待检测到人脸 / 手部 / 皮肤...")
            dpg.configure_item("txt_target", color=(190, 205, 220))
            dpg.set_value("txt_bpm", "心率: --.- BPM")
            dpg.set_value("txt_rpm", "呼吸: --.- RPM")
            dpg.set_value("txt_plv", "空间同步 PLV: --")
            dpg.set_value("txt_tscan_status", "")
            for idx in range(self.MAX_CHANNELS):
                dpg.configure_item(f"ch_row_{idx}", show=False)
                dpg.configure_item(f"series_psd_{idx}", show=False)
            dpg.configure_item("series_tscan", show=False)
            return

        target_color = (115, 235, 175) if snap.has_coherent_signal else (225, 195, 115)
        dpg.set_value("txt_target", f"{snap.target_label} | {snap.signal_status}")
        dpg.configure_item("txt_target", color=target_color)

        dpg.set_value("txt_bpm", f"心率: {snap.global_bpm:5.1f} BPM" if snap.global_bpm > 0 else "心率: --.- BPM")
        dpg.set_value("txt_rpm", f"呼吸: {snap.respiration_rpm:4.1f} RPM" if snap.respiration_rpm > 0 else "呼吸: --.- RPM")
        dpg.set_value("txt_plv", f"空间同步 PLV: {snap.global_plv:.2f}")
        dpg.set_value("txt_tscan_status", snap.toolbox.status_text if snap.toolbox.enabled else "")

        ch_ids: list[str] = []
        for idx in range(self.MAX_CHANNELS):
            row_tag = f"ch_row_{idx}"
            p_tag = f"series_psd_{idx}"
            if idx < len(snap.channels):
                tel = snap.channels[idx]
                ch_ids.append(tel.channel.channel_id)
                dpg.configure_item(row_tag, show=True)
                dpg.set_value(f"ch_cell_name_{idx}", tel.channel.label)
                dpg.set_value(f"ch_cell_bpm_{idx}", f"{tel.bpm:.1f}" if tel.bpm > 0 else "弱信号")
                dpg.set_value(f"ch_cell_pi_{idx}", f"{tel.perfusion_index:.2f} ‰")
                has_ref = tel.plv > 0.0
                dpg.set_value(
                    f"ch_cell_lag_{idx}",
                    f"{tel.phase_lag_ms:+.1f} ms" if (has_ref and tel.snr_db >= -2.5) else "--",
                )
                dpg.set_value(
                    f"ch_cell_qual_{idx}",
                    f"PLV {tel.plv:.2f} | {tel.snr_db:+.1f} dB" if has_ref else f"PLV -- | {tel.snr_db:+.1f} dB",
                )

                p_max = max(float(np.max(tel.psd_power)), 1e-8) if len(tel.psd_power) > 0 else 1.0
                dpg.set_value(p_tag, [tel.psd_freqs_hz.tolist(), (tel.psd_power / p_max).tolist()])
                dpg.configure_item(p_tag, label=tel.channel.channel_id, show=True)
            else:
                dpg.configure_item(row_tag, show=False)
                dpg.configure_item(p_tag, show=False)

        if tb_active:
            tb_offset = (-lead_spacing * (1 + int(self._show_global_ref))) if (self._stacked_leads and n_ch > 0) else 0.0
            tb_mask = snap.toolbox.timestamps >= -self.BVP_WINDOW_SEC
            dpg.set_value(
                "series_tscan",
                [snap.toolbox.timestamps[tb_mask].tolist(), (snap.toolbox.bvp_wave[tb_mask] + tb_offset).tolist()],
            )
            dpg.configure_item("series_tscan", label=f"TS-CAN ({snap.toolbox.bpm:.0f} BPM)", show=True)
        else:
            dpg.configure_item("series_tscan", show=False)

        dpg.set_axis_limits("psd_x_axis", 0.10, BANDS.cardiac_display_hz[1])
        dpg.set_axis_limits("psd_y_axis", -0.05, 1.12)

        if ch_ids:
            dpg.configure_item("combo_band_channel", items=ch_ids)
            focus = min(self._band_focus_idx, len(ch_ids) - 1)
            dpg.set_value("combo_band_channel", ch_ids[focus])
