"""Clean CSV data exporter for physiological waveforms and spatial grid metrics."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from camilla.domain.models import AnalyticsSnapshot


class CSVSessionExporter:
    """Writes current multi-channel waveforms and spatial grid maps to CSV."""

    def __init__(self, output_dir: Path | None = None) -> None:
        if output_dir is None:
            output_dir = Path.cwd() / "exports"
        self.output_dir = output_dir

    def export(self, snapshot: AnalyticsSnapshot) -> tuple[Path, Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        wave_path = self.output_dir / f"waveforms_{stamp}.csv"
        grid_path = self.output_dir / f"spatial_grid_{stamp}.csv"

        # 1. Export time-synchronized multi-channel waveforms
        t_arr = snapshot.global_timestamps
        n_samples = len(t_arr)
        headers = ["time_rel_sec", "global_bvp"]
        for ch_tel in snapshot.channels:
            cid = ch_tel.channel.channel_id
            headers.extend([f"{cid}_bvp", f"{cid}_respiratory", f"{cid}_mayer"])

        with wave_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for i in range(n_samples):
                row_vals: list[str] = [
                    f"{float(t_arr[i]):.4f}",
                    f"{float(snapshot.global_bvp_wave[i]):.5f}",
                ]
                for ch_tel in snapshot.channels:
                    bvp_v = float(ch_tel.bvp_wave[i]) if i < len(ch_tel.bvp_wave) else 0.0
                    rsp_v = float(ch_tel.bands.respiratory[i]) if i < len(ch_tel.bands.respiratory) else 0.0
                    may_v = float(ch_tel.bands.mayer[i]) if i < len(ch_tel.bands.mayer) else 0.0
                    row_vals.extend([f"{bvp_v:.5f}", f"{rsp_v:.5f}", f"{may_v:.5f}"])
                writer.writerow(row_vals)

        # 2. Export 2D spatial grid perfusion & phase metrics
        with grid_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "row",
                    "col",
                    "cell_code",
                    "skin_coverage",
                    "perfusion_index_permille",
                    "phase_lag_ms",
                    "snr_db",
                    "tissue_state",
                ]
            )
            for r in range(snapshot.grid_rows):
                for c in range(snapshot.grid_cols):
                    code = f"R{r + 1}C{c + 1}"
                    writer.writerow(
                        [
                            r + 1,
                            c + 1,
                            code,
                            f"{float(snapshot.skin_coverage_map[r, c]):.3f}",
                            f"{float(snapshot.perfusion_map[r, c]):.4f}",
                            f"{float(snapshot.phase_ms_map[r, c]):.2f}",
                            f"{float(snapshot.snr_db_map[r, c]):.2f}",
                            int(snapshot.tissue_state_map[r, c]),
                        ]
                    )

        return wave_path, grid_path
