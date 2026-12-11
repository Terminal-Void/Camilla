"""Concise rPPG-Toolbox TS-CAN pretrained neural reference engine.

Wraps the official TS-CAN architecture (Liu et al., NeurIPS 2020) and
`UBFC-rPPG_TSCAN.pth` checkpoint from `ubicomplab/rPPG-Toolbox` to provide:
  1. Motion-robust global neural BVP waveform & BPM reference.
  2. Internal 2D living-skin Spatial Attention Mask (`g1`).
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Optional

import cv2
import numpy as np
from scipy import signal as sp_signal
import torch
import torch.nn as nn

from camilla.assets_manager import ModelAssetManager
from camilla.domain.models import ToolboxState


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Attention_mask(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xsum = torch.sum(x, dim=(2, 3), keepdim=True)
        return x / (xsum + 1e-8) * x.size(2) * x.size(3) * 0.5


class TSM(nn.Module):
    def __init__(self, n_segment: int = 10, fold_div: int = 3) -> None:
        super().__init__()
        self.n_segment = n_segment
        self.fold_div = fold_div

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nt, c, h, w = x.size()
        n_batch = nt // self.n_segment
        x = x.reshape(n_batch, self.n_segment, c, h, w)
        fold = c // self.fold_div
        out = torch.zeros_like(x)
        out[:, :-1, :fold] = x[:, 1:, :fold]
        out[:, 1:, fold : 2 * fold] = x[:, :-1, fold : 2 * fold]
        out[:, :, 2 * fold :] = x[:, :, 2 * fold :]
        return out.reshape(nt, c, h, w)


class TSCAN(nn.Module):
    """Exact TSCAN network compatible with `rPPG-Toolbox` pretrained `.pth` weights."""

    def __init__(self, frame_depth: int = 10, img_size: int = 72) -> None:
        super().__init__()
        self.TSM_1 = TSM(n_segment=frame_depth)
        self.TSM_2 = TSM(n_segment=frame_depth)
        self.TSM_3 = TSM(n_segment=frame_depth)
        self.TSM_4 = TSM(n_segment=frame_depth)

        self.motion_conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=True)
        self.motion_conv2 = nn.Conv2d(32, 32, kernel_size=3, bias=True)
        self.motion_conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=True)
        self.motion_conv4 = nn.Conv2d(64, 64, kernel_size=3, bias=True)

        # Preserve upstream spelling `apperance_*` for strict checkpoint compatibility
        self.apperance_conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=True)
        self.apperance_conv2 = nn.Conv2d(32, 32, kernel_size=3, bias=True)
        self.apperance_conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=True)
        self.apperance_conv4 = nn.Conv2d(64, 64, kernel_size=3, bias=True)

        self.apperance_att_conv1 = nn.Conv2d(32, 1, kernel_size=1, bias=True)
        self.attn_mask_1 = Attention_mask()
        self.apperance_att_conv2 = nn.Conv2d(64, 1, kernel_size=1, bias=True)
        self.attn_mask_2 = Attention_mask()

        self.avg_pooling_1 = nn.AvgPool2d((2, 2))
        self.avg_pooling_2 = nn.AvgPool2d((2, 2))
        self.avg_pooling_3 = nn.AvgPool2d((2, 2))

        self.dropout_1 = nn.Dropout(0.25)
        self.dropout_2 = nn.Dropout(0.25)
        self.dropout_3 = nn.Dropout(0.25)
        self.dropout_4 = nn.Dropout(0.50)

        dense_in = {36: 3136, 72: 16384}[img_size]
        self.final_dense_1 = nn.Linear(dense_in, 128, bias=True)
        self.final_dense_2 = nn.Linear(128, 1, bias=True)

    def forward_with_attention(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff_input = self.TSM_1(inputs[:, :3])
        d1 = self.TSM_2(torch.tanh(self.motion_conv1(diff_input)))
        d2 = torch.tanh(self.motion_conv2(d1))

        r1 = torch.tanh(self.apperance_conv1(inputs[:, 3:]))
        r2 = torch.tanh(self.apperance_conv2(r1))

        g1 = self.attn_mask_1(torch.sigmoid(self.apperance_att_conv1(r2)))
        d4 = self.dropout_1(self.avg_pooling_1(d2 * g1))
        r4 = self.dropout_2(self.avg_pooling_2(r2))

        d5 = self.TSM_4(torch.tanh(self.motion_conv3(self.TSM_3(d4))))
        d6 = torch.tanh(self.motion_conv4(d5))

        r5 = torch.tanh(self.apperance_conv3(r4))
        r6 = torch.tanh(self.apperance_conv4(r5))

        g2 = self.attn_mask_2(torch.sigmoid(self.apperance_att_conv2(r6)))
        d8 = self.dropout_3(self.avg_pooling_3(d6 * g2))
        d9 = d8.reshape(d8.size(0), -1)
        out = self.final_dense_2(self.dropout_4(torch.tanh(self.final_dense_1(d9))))
        return out, g1.mean(dim=(0, 1))


class ToolboxNeuralEngine:
    """Thread-safe wrapper around rPPG-Toolbox pretrained TS-CAN."""

    def __init__(self, asset_manager: ModelAssetManager) -> None:
        self._assets = asset_manager
        self._device = _select_device()
        self._lock = threading.Lock()
        self._enabled = False
        self._model: Optional[TSCAN] = None
        self._state = ToolboxState(device_name=self._device.type.upper())

    @property
    def state(self) -> ToolboxState:
        with self._lock:
            return self._state

    def set_enabled(self, enabled: bool, async_load: bool = True) -> None:
        with self._lock:
            self._enabled = enabled
            if not enabled:
                self._state = ToolboxState(
                    enabled=False,
                    is_ready=self._model is not None,
                    device_name=self._device.type.upper(),
                    status_text="未启用",
                )
                return
            if self._model is not None:
                self._state.enabled = True
                self._state.is_ready = True
                self._state.status_text = f"TS-CAN 已就绪 [{self._device.type.upper()}]"
                return
            self._state = ToolboxState(
                enabled=True,
                is_ready=False,
                device_name=self._device.type.upper(),
                status_text="正在加载 TS-CAN 权重...",
            )

        if async_load:
            threading.Thread(target=self._load_weights, daemon=True).start()
        else:
            self._load_weights()

    def _load_weights(self) -> None:
        path = self._assets.ensure_available("tscan_ubfc", allow_download=True)
        if path is None:
            with self._lock:
                self._state.status_text = "TS-CAN 权重文件缺失"
            return
        try:
            raw_sd = torch.load(str(path), map_location="cpu", weights_only=True)
            sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in raw_sd.items())
            net = TSCAN(frame_depth=10, img_size=72)
            net.load_state_dict(sd, strict=True)
            net.to(self._device)
            net.eval()
            with self._lock:
                self._model = net
                self._state.is_ready = True
                if self._enabled:
                    self._state.status_text = f"TS-CAN 已就绪 [{self._device.type.upper()}]"
        except Exception as exc:
            with self._lock:
                self._state.status_text = f"加载失败: {exc}"

    def infer(
        self,
        timestamps: np.ndarray,
        crops_72_rgb: np.ndarray,
        grid_shape: tuple[int, int],
        fs: float = 30.0,
    ) -> ToolboxState:
        with self._lock:
            enabled = self._enabled
            model = self._model
            cur = self._state

        if not enabled or model is None:
            return cur

        usable = (len(crops_72_rgb) // 10) * 10
        if usable < 60:
            return cur

        clip = crops_72_rgb[-usable:].astype(np.float32)
        ts_clip = timestamps[-usable:]

        # DiffNormalized + Standardized channels matching rPPG-Toolbox BaseLoader
        diff = (clip[1:] - clip[:-1]) / (clip[1:] + clip[:-1] + 1e-7)
        d_std = float(np.std(diff))
        if d_std > 1e-7:
            diff /= d_std
        diff = np.concatenate([diff, np.zeros((1, 72, 72, 3), dtype=np.float32)], axis=0)

        std_c = clip - float(np.mean(clip))
        s_std = float(np.std(std_c))
        if s_std > 1e-7:
            std_c /= s_std

        combined = np.concatenate([diff, std_c], axis=-1)
        x_in = torch.from_numpy(np.ascontiguousarray(np.transpose(combined, (0, 3, 1, 2)))).to(self._device)

        with torch.no_grad():
            pred_diff, att_2d = model.forward_with_attention(x_in)
            diff_np = pred_diff.detach().cpu().numpy().reshape(-1)
            att_np = att_2d.detach().cpu().numpy()

        bvp = sp_signal.detrend(np.cumsum(diff_np))
        sos = sp_signal.butter(3, [0.70, 3.00], btype="bandpass", fs=fs, output="sos")
        bvp_clean = sp_signal.sosfiltfilt(sos, bvp).astype(np.float32)
        b_std = float(np.std(bvp_clean))
        if b_std > 1e-6:
            bvp_clean /= b_std

        nperseg = min(len(bvp_clean), int(6.0 * fs))
        freqs, psd = sp_signal.welch(bvp_clean, fs=fs, nperseg=nperseg, nfft=max(512, nperseg * 2))
        band = (freqs >= 0.70) & (freqs <= 3.00)
        bpm = float(freqs[band][int(np.argmax(psd[band]))] * 60.0) if np.any(band) else 0.0

        rows, cols = grid_shape
        att_grid = cv2.resize(att_np.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
        amin, amax = float(np.min(att_grid)), float(np.max(att_grid))
        att_norm = (att_grid - amin) / (amax - amin) if (amax - amin) > 1e-6 else np.full((rows, cols), 0.5, dtype=np.float32)

        updated = ToolboxState(
            enabled=True,
            is_ready=True,
            device_name=self._device.type.upper(),
            status_text=f"TS-CAN [{self._device.type.upper()}]: {bpm:.1f} BPM",
            timestamps=(ts_clip - ts_clip[-1]).astype(np.float32),
            bvp_wave=bvp_clean,
            bpm=bpm,
            attention_grid=att_norm.astype(np.float32),
        )
        with self._lock:
            if self._enabled:
                self._state = updated
        return updated
