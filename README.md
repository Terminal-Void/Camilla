# Camilla — 空间皮肤微循环与多分区脉搏波监测仪

基于跨平台 `DearPyGui`、多模态皮肤目标识别与光学容积描记（rPPG / iPPG）的生命科学桌面监测系统。支持通过普通摄像头实时捕捉心率、呼吸调制与空间网格微循环特征，并对任意点选/组合的多个皮肤分区同步绘制实时血容积脉搏波（BVP）。

## 快速运行

```bash
# 使用真实摄像头启动（若无可用摄像头会自动切换至数字皮肤体模）
uv run camilla

# 直接使用内置生物物理数字皮肤体模启动（用于算法基准测试或无摄像头演示）
uv run camilla --phantom

# 运行单元测试
uv run pytest -v
```

## 核心功能（保持精炼）

1. **多模态生理目标与活体皮肤识别 (`vision/` & `analytics/`)**
   - 自动识别 **人脸解剖区**（MediaPipe 478 点随动掩码，自动剔除眼睛眨动与嘴部说话伪影，加微颤死区防抖）或 **手部 / 局部皮肤组织**（21 点手部关键点与双空间色度分割）。
   - 结合光学高光/阴影剔除、心搏频段信噪比（SNR）与空间相位锁定值（PLV）区分活体灌注皮肤与静态背景。
2. **三层空间微循环网格映射**
   - **灌注强度 (PI ‰)**：局部脉搏波相对搏动幅值分布；
   - **相对相位差 (Δt ms)**：基于 Hilbert 变换的各网格脉搏到达时间偏移；
   - **信号质量 / 注意力**：各网格频域信噪比（启用 `TS-CAN` 时切换显示神经网络皮肤空间注意力权重）。
3. **交互式多分区实时脉搏波与多频段拆解 (`rppg/` & `ui/`)**
   - 左键点击网格即可增删监测通道（支持将多个网格合并为一个组合解剖分区），支持**多导联分道监护**与**同轴叠加比对相位**。
   - 内置向量化 **POS / CHROM** 物理提取算法，并集成 `rPPG-Toolbox` 预训练 **TS-CAN** 深度学习参考通道。
   - 支持单通道**三频段节律拆解**（心搏波 `0.7–3.0 Hz` / 呼吸调制波 `0.15–0.45 Hz` / 低频血管波 `0.05–0.15 Hz`）、Welch 功率谱与一键 CSV 数据导出。

## 面向对象分层架构

```text
src/camilla/
├── domain/          # 纯数据领域模型与值对象 (GridCell, MonitoringChannel, AnalyticsSnapshot)
├── sources/         # 视频源抽象接口 FrameSource (WebcamFrameSource, PhysiologicalPhantomSource)
├── vision/          # 目标识别策略 TargetDetector (AutoSubjectRecognizer, Face, Hand, OpticalSkinSegmenter)
├── rppg/            # 脉冲提取策略 SpatialPulseExtractor (POS, CHROM) & ToolboxNeuralEngine (TS-CAN)
├── analytics/       # 多频段滤波 MultiBandFilterBank 与空间同步/活体分析 SpatialPhysiologyAnalyzer
├── session/         # 均匀重采样环形缓冲 TemporalGridBuffer, CSV 导出器与 WorkbenchController
└── ui/              # 跨平台中文字体主题与 DearPyGui 双栏监护视图 CamillaDesktopApp
```
