"""Clean CSV data exporter with collision-safe paired filenames."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from camilla.domain.models import AnalyticsSnapshot


class CSVSessionExporter:
    """Writes current multi-channel waveforms and spatial grid maps to unique CSV files."""

    def __init__(self, output_dir: Path | None = None) -> None:
        if output_dir is None:
            output_dir = Path.cwd() / "exports"
        self.output_dir = output_dir

    def _allocate_pair(self) -> tuple[Path, Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        base_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        for suffix in range(1000):
            tag = base_stamp if suffix == 0 else f"{base_stamp}_{suffix:02d}"
            wave_path = self.output_dir / f"waveforms_{tag}.csv"
            grid_path = self.output_dir / f"spatial_grid_{tag}.csv"
            try:
                with wave_path.open("x", encoding="utf-8"):
                    pass
                try:
                    with grid_path.open("x", encoding="utf-8"):
                        pass
                except FileExistsError:
                    wave_path.unlink(missing_ok=True)
                    continue
                return wave_path, grid_path
            except FileExistsError:
                continue
        raise FileExistsError("Unable to allocate unique CSV export filename")

    def export(self, snapshot: AnalyticsSnapshot) -> tuple[Path, Path]:
        wave_path, grid_path = self._allocate_pair()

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

        with grid_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "row",
                    "col",
                    "cell_code",
                    "roi_coverage",
                    "green_ac_dc_permille",
                    "rel_phase_offset_ms",
                    "snr_db",
                    "coherence_state",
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
