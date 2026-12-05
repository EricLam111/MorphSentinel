# MorphSentinel — 印前物理风险先验 × 印中多帧前兆监控系统

## Only for Human（项目初衷与停止原因）

> **Status: Archived / Stopped**

- **Purpose（项目目的）:**  
  Pure camera-based 3D print monitoring is reactive—it only notices failures after they start. MorphSentinel was built to combine **pre-print 3D thermo-mechanical physics (`MorphCheck`)** with **live multi-frame precursor monitoring (`PrintSentinel`)**: predict *where* (`Hotspot`) and *when* (`layer_num`) a model is most likely to warp, shift, or fail before printing starts, guide camera placement to avoid blind spots, and feed that risk prior into the live monitor to catch precursors earlier.

- **What Stopped This Project（为什么停止当前项目）:**  
  Although the technical pipeline works as designed (`0 / 35` OOD Unsafe False Negatives with the RTX 3060 5-GNN conformal gate, `12.9×` speedup, and `117.6 s` synthetic lead time), hands-on testing on the workstation exposed a fundamental product flaw:
  1. **Duplicates Bambu Lab's existing ecosystem:** Bambu Studio already warns about overhangs/brims before slicing, and Bambu Handy / X1 AI already provides camera alerts and pause.
  2. **Reactive pausing does not save the print:** Once a corner visibly warps on camera, pausing the machine cannot un-warp it—and stopping a print remotely when you cannot see the physical result is disruptive rather than useful.
  3. **The novel core needs a different product:** The only genuinely original part here is the fast, uncertainty-guaranteed 3D print-mechanics surrogate, which is wasted on passive heatmaps and camera alarms. Solving the real problem requires proactive prevention (auto-modifying G-code speed/acceleration per layer, localized corner mouse-ears, stress-minimizing orientation) rather than a monitoring dashboard.

*(For full evaluation details and pivot analysis, see [Product_Evaluation_and_Pivot_Report.pdf](reports/Product_Evaluation_and_Pivot_Report.pdf) / [中文版](reports/Product_Evaluation_and_Pivot_Report_CN.pdf).)*

---

**Pre-Print Voxel Mechanics + Conformal Uncertainty Gate + Live Spatiotemporal Precursor Sentinel**  
*在打印开始前定位最易翘边、倾覆与悬垂炒面的三维失效点并消除相机盲区；在打印中用单向时空先验拉长预警提前量（Lead Time）且保持零误报。*

> **当前状态声明（Prototype / SYNTHETIC）：**  
> 本仓库已在程序化三维有限元基准集与透视对齐合成打印会话（`SYNTHETIC`）上跑通全链路闭环与消融评测，尚未在物理 3D 打印机与真实录制视频上完成硬件验收。合成评测报告永远不会开启 `Auto-Pause Gate`。

---

## 核心架构与安全红线

本项目划分为两个有界上下文（详见 [GLOSSARY-MAP.md](GLOSSARY-MAP.md)）：

1. **印前物理评估上下文（[backend/preprint/](backend/preprint/GLOSSARY.md)）**：
   - 输入 `.stl` / `.3mf` 网格 + **Process Context**（耗材种类、层高、Brim 裙边、支撑开关，支持从 `.3mf` / `.gcode` 自动解析）。
   - 纯 Python 自适应有界体素化（`1,500–3,500` 有效体素，免外部 Gmsh 二进制依赖），对 **Thermal Peel Risk**（底角热收缩剥离，对应 `warping`）、**Cantilever Deflection Risk**（喷头拖拽倾覆，对应 `part_shift` / `detachment`）与 **Unsupported Overhang**（无支撑悬垂，对应 `spaghetti`）建模；支撑保守地不计入抗热剥离约束（[ADR 0004](backend/preprint/docs/adr/0004-conservative-support-and-brim-boundary-conditions.md)）。
   - **5 模型融合 `VoxelGNN` 集成 + 归一化分裂共形门控（`ConformalGate`）**：常见几何快速输出风险场，分布外奇异 STL 或临界高危设计自动触发 **Solver Escalation** 调用体素有限元，消除分布外 **Unsafe False Negative**。
   - **三维防遮挡与热床四角标定（`BedCalibration`）**：通过体素视线投射检测 **Occlusion Zone**（视觉盲区）并搜索最佳摆放旋转角，导出结构化 **Print Risk Profile**。

2. **印中视觉哨兵上下文（[backend/monitor/](backend/monitor/GLOSSARY.md)）**：
   - 消费 **Print Risk Profile** 映射为 **Spatiotemporal Prior**，严格执行**高危层 + Hotspot ROI 单向增敏**（疑似阈值温和下探至最低 `0.38`、持续确认由 `4/6` 放宽至 `3/6`、叠加最高 `1.4×` 先验乘子）；非高危区 100% 保持原基线兜底热床油污等偶发翻车，未标定时平滑退化为纯层号区间增敏（[ADR 0001](backend/monitor/docs/adr/0001-one-way-hotspot-sensitivity-boost.md)）。
   - **三大安全铁律**（[全局 ADR 0001](docs/adr/0001-spatiotemporal-prior-modifies-never-triggers.md)、[全局 ADR 0002](docs/adr/0002-pause-only-and-non-synthetic-autopause-gate.md)）：
     1. **无持续视觉证据绝不盲触发报警或暂停**（时空先验与遥测仅修正持续视觉证据）；
     2. **仅限暂停（Pause-Only）**：全仓仅提供 `pause` / `resume`，不存在任何 `stop` / `cancel` 指令；
     3. **有据拒答（Diagnosis Abstention）**：关键帧不足 3 帧、引用缺失遥测或编造未登记 `Hotspot` 时强制拒答；`synthetic: true` 报告永不解锁 `Auto-Pause Gate`。

---

## 快速启动（Windows / Linux 通用）

需要 Python 3.12+（已在 Python 3.14 与 3.12 验证）与 Node 20+（`pnpm`）。

```powershell
# 1. 创建虚拟环境并安装后端（本地可用轻量 CPU PyTorch；GPU 训练见 UBUNTU_GPU_TODO.md）
python -m venv backend\.venv
backend\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
backend\.venv\Scripts\python -m pip install -e "backend[dev]"

# 2. 生成印中透视对齐配对会话集 + 原合成基线会话，并运行留出集四档消融评测
backend\.venv\Scripts\python -m monitor.demo.make_synthetic
backend\.venv\Scripts\python -m demo.make_paired_dataset
backend\.venv\Scripts\python -m monitor.eval.evaluate --split test

# 3. 运行全套自动化测试
backend\.venv\Scripts\python -m pytest backend/tests -q

# 4. 构建 React + Three.js 前端工作台并启动统一服务（默认 http://127.0.0.1:8000）
cd frontend
pnpm install
.\node_modules\.bin\tsc -b; .\node_modules\.bin\vite build
cd ..
backend\.venv\Scripts\python -m monitor.cli serve
```

> 说明：统一 FastAPI 服务入口位于 `backend/server/main.py`（`uvicorn server.main:app` 或 `python -m monitor.cli serve`），自动优先加载 `checkpoints/full`，若尚未推送 GPU 完整权重则自动回退 `checkpoints/demo` 或精确体素有限元模式。

---

## Linux + RTX 3060 完整模型训练回传工作流

完整 `1,150` 样本三维体素数据集生成、5 模型 `200 epochs` CUDA 训练、共形校准与 `OOD Unsafe FN == 0` 基准验证步骤已整理在 **[UBUNTU_GPU_TODO.md](UBUNTU_GPU_TODO.md)**。在 Ubuntu GPU 机器训练完成并 `git push` 回传 `checkpoints/full/` 与 `reports/preprint_benchmark.*` 后，本机 `git pull` 即可无缝启用完整 GPU 权重。

---

## 物理常数标定说明（`config/default.yaml`）

体素有限元采用等效热收缩线弹性与顶层水平喷头剪切双工况做相对风险排序（`PLA: 16.0 MPa`, `PETG: 14.5 MPa`, `ABS/ASA: 16.0 MPa`, `allowable_deflection_mm: 0.2`, `nozzle_force_n: 3.0`），已通过单调性与锚点测试标定（20mm PLA 方块安全 < 1.0；无裙边薄壁 ABS 盒热剥离 ≥ 1.0；8×8×80 细高塔悬臂挠度 ≥ 1.0；开启 Brim 严格降低剥离指数）。用于真实打印机前需基于真实翘边/脱落录制会话重新标定阈值。

---

## 进度核对清单（Status Checklist）

- [x] **领域模型与架构决策**：[GLOSSARY-MAP.md](GLOSSARY-MAP.md)、双上下文 `GLOSSARY.md`、7 份 ADR、中文实施方案 DOCX/PDF（`docs/`）。
- [x] **M1 印前体素物理与防遮挡引擎**：`.stl`/`.3mf`/`.gcode` 解析、有界体素化、双工况体素有限元、热点聚类、四角透视标定与视线遮挡旋转搜索。
- [x] **M2 5-GNN 集成与共形门控管线**：图特征构建、5 模型集成 + 随机先验、归一化分裂共形校准、`Solver Escalation` 与评测脚本（本地 CPU `demo` 已跑通；完整 `full` 200-epoch GPU 权重待按 [UBUNTU_GPU_TODO.md](UBUNTU_GPU_TODO.md) 训练回传）。
- [x] **M3 印中监控与单向时空先验**：`p=0` 逐帧等价基线保证、高危层+ROI 单向增敏、热点锚定有据诊断、仅暂停干预。
- [x] **M4 配对合成会话与消融实验**：15 组透视对齐配对会话（9 组冻结留出测试集），`full` 模式将中位 **Lead Time** 从 `77.0 s` 提升至 `117.6 s`（`subtle_hotspot_warp` 从 `74.4 s` 提升至 `122.4 s`），**FAPH** 保持 `0.00`。
- [x] **M5 统一后端与三阶段前端工作台**：FastAPI REST + WebSocket + React / Three.js / Recharts 单页三阶段界面。
- [x] **Linux RTX 3060 完整权重训练**（已完成 `full` 1,150 样本 200-epoch 5-GNN CUDA 训练与共形校准：`id_test` / `ood` 均实现 `0` 漏报 Unsafe FN，非升级样本 CUDA 推理加速 `12.9x`，详见 `reports/preprint_benchmark.md` 与 `reports/MorphSentinel_Report.pdf`）。
- [ ] **真机硬件与真实数据集验收**（需真实拓竹 LAN MQTT + USB 侧置相机录制 ≥60 训练 + ≥15 留出会话）。
