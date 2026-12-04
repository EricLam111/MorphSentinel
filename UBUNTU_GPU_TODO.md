# MorphSentinel — Ubuntu Linux + RTX 3060 训练与回传指南

本地 Windows 环境已完成全部代码开发、体素物理有限元验证、印中四档消融评测、前端生产构建与轻量 CPU `demo` 代理验证。将仓库推送至 GitHub 后，按以下步骤在 **Ubuntu + RTX 3060** 上完成完整 `1,150` 样本训练并推回即可。

---

## 1. 拉取仓库并配置 CUDA Python 3.12 环境

```bash
git clone <YOUR_GITHUB_REPO_URL> morphsentinel
cd morphsentinel

conda create -y -n morphsentinel python=3.12 pip
conda activate morphsentinel

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e "backend[dev]"

python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 2. 生成完整 1,150 样本三维体素成型物理数据集 (`full`)

生成 **650 训练 / 200 共形校准 (`Calibration Set`) / 150 分布内测试 (`ID Test`) / 150 分布外压力测试 (`OOD`)**（多核并行耗时约 2–3 分钟）：

```bash
PYTHONPATH=backend python -m preprint.generate_dataset \
  --mode full \
  --out-dir data/preprint/full \
  --seed 42
```

---

## 3. 在 RTX 3060 上训练 5 模型体素图神经网络集成 (`200 epochs`)

```bash
PYTHONPATH=backend python -m preprint.gnn_ensemble \
  --data-dir data/preprint/full \
  --ckpt-dir checkpoints/full \
  --epochs 200 \
  --num-members 5 \
  --batch-size 8 \
  --device cuda
```

---

## 4. 共形不确定性标定与完整基准评测 (`OOD Unsafe FN == 0`)

```bash
# 仅在 200 样本 Calibration Set 上标定归一化分裂共形分位数 (alpha = 0.02)
PYTHONPATH=backend python -m preprint.conformal \
  --data-dir data/preprint/full \
  --ckpt-dir checkpoints/full \
  --device cuda

# 运行 ID + OOD 基准评测并测量 RTX 3060 GNN vs 体素 FEA 真实加速比 -> reports/preprint_benchmark.{json,md}
PYTHONPATH=backend python -m preprint.benchmark \
  --data-dir data/preprint/full \
  --ckpt-dir checkpoints/full \
  --out-dir reports \
  --device cuda
```

确认终端输出的 `reports/preprint_benchmark.md` 中：
- `ood -> Unsafe False Negatives, conformal gate + FEA escalation: 0`
- `latency -> speedup` 展示 CUDA 推理相对体素有限元的加速倍数。

---

## 5. 提交 `checkpoints/full` 与评测报告并推回 Windows

`.gitignore` 已配置为跟踪 `checkpoints/` 与 `reports/`（权重体积仅约 2–4 MB，排除大体积 `data/preprint/*.npz`）：

```bash
git add checkpoints/full reports/preprint_benchmark.json reports/preprint_benchmark.md
git commit -m "Train full 5-GNN ensemble + conformal gate on RTX 3060"
git push
```

回到本机 `C:\Users\ericl\Documents\GitHub\MorphSentinel` 执行 `git pull` 后，FastAPI 服务（`load_engine()`）会自动优先加载 `checkpoints/full` 权重并在三阶段工作台中生效。
