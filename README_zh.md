# hybrid-previz（中文使用说明）

一个自包含、跨 Agent（支持 **Antigravity** / **Codex** / **Claude Code**）的 **Skill**：将本地参考视频转化为可编辑的 10 部件人偶 **Blender Cycles 白模预演（White-Model / Blockout）**。

> **核心流程**：0 token 本地 CV/3D 数学参考提取 → Agent 编写干净的 `build.py` → 独立三角色严格质检（`visual` / `geometry` / `lead`）→ 1080p OptiX 渲染与交付打包。

**零硬编码路径、零必填环境变量**，解压即用。

---

## 为什么采用混合路线（Hybrid）？

- **优于纯本地模板生成器**：不使用死板的预设房间、假平面挡板或脆弱的启发式规则。
- **稳于纯大模型从零盲猜**：先用本地脚本提取平滑后的相机旋转（固定三脚架自动锁定）、拼接后的人体轨迹与关键点、深度/场景类型及开放词表道具提示，避免大模型猜反俯仰角或漏掉远景人物。
- **严格质量门禁**：强制执行 `visual` / `geometry` / `lead` 三角色独立验收（`lead` 四个维度全部 `>= 90` 分），并落实背景语义、大摇镜三段核验、禁止假平面等硬红线。

---

## 目录结构

```text
hybrid-previz/
├── SKILL.md                          # 跨 Agent Skill 入口说明
├── README.md                         # 英文说明
├── README_zh.md                      # 中文说明（本文件）
├── references/
│   ├── hard-redlines.md              # 背景、摇镜、假平面、姿态与止损硬红线
│   └── lite-variant.md               # 可选：本地 VLM 预检省 token 变体（路线 1-Lite）
└── scripts/
    ├── setup_check.py                # 检查外部依赖并预下载约 0.95 GB 模型权重
    ├── hardware_probe.py             # 实时探测 CPU/RAM/GPU 利用率并计算最大安全并发数
    ├── extract_refs.py               # 跨平台本地 CV/3D 参考 JSON 提取入口
    ├── extract_refs.ps1              # Windows PowerShell 快捷封装
    ├── route1_pipeline.py            # 可移植的 build / preview / final / publish 运行器
    ├── extract/                      # 内置 0-token CV/3D 提取脚本
    │   ├── extract_camera.py         # CPU 光流 + SVD 相机运动提取
    │   ├── extract_humans.py         # YOLO11m-pose + ByteTrack + 高斯平滑与轨迹拼接
    │   ├── extract_scene.py          # Depth Anything V2 Small (FP16) + YOLO11m
    │   └── extract_props_sam2.py     # Grounding DINO tiny + SAM2.1 hiera tiny
    └── pipeline/                     # 内置 Blender 管线脚本、质检提示词与人偶 .blend 资产
```

---

## 安装方式

将 `hybrid-previz` 整个文件夹复制到对应 Agent 的 skills 目录中即可（具体路径以工具配置为准）：

- **Antigravity**：`<skills-dir>/hybrid-previz/`
- **Codex**：`<skills-dir>/hybrid-previz/`
- **Claude Code**：`<skills-dir>/hybrid-previz/`

无需额外安装其他配套 skill 仓库。

---

## 外部依赖

编排脚本、提取代码、质检提示词与人偶资产已全部内置。宿主机需准备以下环境：

### 1. 系统工具（加入 `PATH`）
- **Blender**（Cycles 渲染；NVIDIA 显卡建议支持 OptiX）
- **ffmpeg** 与 **ffprobe**

### 2. Python 依赖包
安装到用于提取与管线运行的 Python 环境中（NVIDIA 显卡建议安装 CUDA 版 `torch`）：

```bash
pip install torch ultralytics transformers scipy opencv-python numpy Pillow
```

### 3. 模型权重（总计约 0.95 GB，不随仓库提交）
首次运行会自动下载，也可用 `setup_check.py` 提前拉取：
- `yolo11m-pose.pt`（约 40.5 MB）
- `yolo11m.pt`（约 38.8 MB）
- `depth-anything/Depth-Anything-V2-Small-hf`（约 94.6 MB）
- `IDEA-Research/grounding-dino-tiny`（约 657.4 MB）
- `facebook/sam2.1-hiera-tiny`（约 148.7 MB）

---

## 首次初始化

```bash
# 1. 检查 Blender、ffmpeg、ffprobe、Python 包与 CUDA 状态
python scripts/setup_check.py

# 2. 预下载全部 5 个模型权重（约 0.95 GB）
python scripts/setup_check.py --download-models

# 可选：指定自定义模型缓存目录
python scripts/setup_check.py --download-models --cache-dir /path/to/model-cache
```

若 HuggingFace 下载较慢，可在终端提前设置镜像变量 `HF_ENDPOINT` 后再运行 `--download-models`。

---

## 可选环境变量与参数

**所有环境变量均为非必填。** 解析优先级为：**CLI 参数 > 可选环境变量 > `PATH` / 默认路径**。

| 用途 | CLI 参数 | 可选环境变量 | 默认回退 |
| --- | --- | --- | --- |
| 提取脚本使用的 Python | `--python` | `LOCAL_BAIMO_PYTHON` | `PATH` 中的 `python3` / `python` |
| 模型缓存目录（HF/Torch/YOLO） | `--cache-dir` | `HF_HOME` / `TORCH_HOME` / `YOLO_CONFIG_DIR` | 各库默认缓存位置 |
| Blender 可执行文件 | `--blender` | `WHITE_BLENDER` / `BLENDER` | `PATH` 中的 `blender` / `blender-launcher` |
| 共享 GPU 锁目录 | `--lock-dir` | `BAIMO_WORK_ROOT` | `<job>/..` |
| 交付输出目录 | `--delivery-root` | `BAIMO_DELIVERY_ROOT` | `<job>/../delivery` |

---

## 标准 5 步工作流（路线 1）

为每个视频准备独立的 `<job>` 目录，内含：`frames/`（按序命名的 JPG 帧）、UTF-8（**无 BOM**）编码的 `source.json`、`incoming/01_original.mp4`、`original.m4a`、`reference_*.jpg`、`reference_camera.json`。

```bash
# 1. 本地 CV/3D 数学参考提取（0 LLM token）
python scripts/extract_refs.py --job "<job绝对路径>"
# Windows PowerShell 快捷方式：
# & "./scripts/extract_refs.ps1" -Job "<job绝对路径>"

# 2. Agent 读取 _local_camera.json / _local_humans.json / _local_scene.json
#    以及关键源视频帧，编写干净的 <job>/build.py

# 3. 构建 Blender 场景并渲染预览（--workers auto 自动按实时 GPU/CPU/RAM 调并发）
python scripts/route1_pipeline.py build "<job绝对路径>"
python scripts/route1_pipeline.py preview "<job绝对路径>" --workers auto

# 4. 独立三角色严格质检（visual / geometry / lead，lead 四项均需 >= 90）
#    严格执行 references/hard-redlines.md（单镜头最多 2 轮 patch，否则升级 rebuild_shot）

# 5. 最终 1080p OptiX 渲染并打包交付
python scripts/route1_pipeline.py final "<job绝对路径>" --workers auto
python scripts/route1_pipeline.py publish "<job绝对路径>" --delivery-root "<交付目录绝对路径>"
```

### 硬红线速览（详见 `references/hard-redlines.md`）
1. **背景语义红线**：缺失重要建筑/店铺/墙体/门口/行道树（塌成纯灰背景），或在人物身后凭空捏造大遮挡物，一律判 `major` 打回。
2. **大摇镜三段核验**：`|yaw| > 10°` 的镜头必须分开核验 **首 / 中 / 尾** 三段，不可只看中尾段放行。
3. **禁止假平面**：不得用无透视特征的大平板/灰墙堵死天空或街道消失点；宁可留出天空也不要假几何。
4. **人物完整与姿态自然**：删短轨迹前必须对照源视频帧（不得误删远景真人）；背身转头禁止写死恒定角度；背光/门口光源功率克制（如 `150–250 W`），防止圆头过曝。
5. **单镜头 2 轮止损**：局部问题 `<= 3` 处走 `patch`；背景结构错误或连续 2 轮 `patch` 失败则升级 `rebuild_shot`，并保留已通过镜头不动。

---

## 动态硬件感知与最大并发

不再写死并发数。运行批量任务前，Skill 会自动探测当前宿主机实时 CPU 核心/利用率、内存剩余与占用率、GPU 显存与利用率，并据此最大化安全并发：

```bash
python scripts/hardware_probe.py          # 人类可读报告
python scripts/hardware_probe.py --json   # 供 Agent / 脚本直接解析的 JSON
```

- **本地提取（`extract_concurrency`）**：按每张 GPU 可用显存（按 FP32 SAM2 峰值约 4.5 GB/任务预留安全边际）、实时 GPU 利用率、可用内存（约 3.5 GB/任务）与空闲 CPU 核心数自动拉满并发；若检测到与本地 VLM 共享显存或 GPU 利用率 `>= 85%`，会自动回落到 `1`。
- **Blender OptiX 渲染（`route1_pipeline.py --workers auto`）**：通过 `_gpu.lock` 按 GPU 串行化，默认 `--workers auto` 在启动时调用 `hardware_probe.py`，按实时显存/GPU 利用率/内存/CPU 自动选择 `1–4` 个 worker。
- **Agent 编写代码 / 质检（`agent_qa_concurrency`）**：按当前空闲 CPU 与可用内存自动扩展并发上限（同时受 API 速率限制约束），并在批次推进过程中按需重新探测。

如需把 `visual` / `geometry` 预检卸载到本地 VLM 以节省云端 token，请参阅 [references/lite-variant.md](references/lite-variant.md)。

---

## 提示词例子（批量处理视频）

因为完整流程、硬红线和并发规范都已经写在 Skill（`SKILL.md` 与 `references/`）里了，平时**不需要写一大段说明**，直接说一句话就行：

### 日常精简版（推荐）

```text
用路线1，处理下 <视频目录绝对路径> 下的 50 个视频，每五分钟汇报下进度。
```

需要指定交付位置或省 token 变体时，顺带补一句即可：

```text
用路线1，处理下 <视频目录绝对路径> 下的 50 个视频，交付到 <交付目录绝对路径>，每五分钟汇报下进度。
```

```text
用路线1-Lite，处理下 <视频目录绝对路径> 下的 50 个视频，visual/geometry 先走本地 VLM 预检，你负责 lead 终审，每五分钟汇报下进度。
```

> **为什么可以这么短？** Agent 会自动读取 `SKILL.md`、`references/hard-redlines.md` 以及 `scripts/pipeline/prompts/` 里的规范来执行提取、`build.py` 编写、三角色独立质检、止损和最终 1080p 渲染交付。只有你想覆盖默认行为（比如更换交付目录、跳过某几个文件、限制并发数、改用路线 1-Lite）时，才需要在提示词里额外说明。
