# UCAS-GPU-Arch-Exam-Assistant

**中国科学院大学《GPU架构与编程》期末离线双引擎考场助手**（Apple Silicon 统一内存加速 · 全程 `127.0.0.1` 零外网依赖 · 三重防崩架构）

本项目面向《GPU架构与编程》线下开卷/纸质卷场景，深度融合混合向量检索（Hybrid RAG）、12 类 GPU/CUDA/CANN 纯 Python 确定性公式与代码验算器、多选题两阶段独立复核，以及原生多模态大模型推理（`oMLX` + `Inkling 2 Mini` 主引擎 & `llama.cpp` + `Qwen3-4B` 独立热备），并提供**零进程依赖的纯静态急救速查网页**。

---

## 核心特性

1. **双引擎三档无缝切换（全程离线 `127.0.0.1`）**
   - **主力极速档（默认）**：`oMLX` + `mlx-community/Inkling-2-Mini-oQ4e-mtp`（`思考 Off`，Looped MoE 每 Token 仅激活 ~3.4B 参数 + DSpark MTP 多 Token 投机解码 + BF16 原生视觉编码器），平均 ~8 秒/题，低功耗长续航。
   - **主力攻坚档（0 秒零重载切档）**：同一驻留模型一键切换 `思考 Medium`，针对压轴不定项多选、复杂 SIMT 掩码栈推演、CUDA / Ascend C (CANN) / TileLang 代码填空进行深度推演。
   - **独立热备档（进程级容灾）**：`llama.cpp` (`llama-server` Metal/CPU/CUDA/Vulkan) + `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`，主引擎异常或极限低电量时无缝接管；跨平台（Windows / Linux / macOS）通用。
2. **针对纸质卷考场的实战提效设计**
   - **代码母本极速模糊搜索一键填入**：输入 1~2 个特征词（如 `PictureKernel`、`softmax`、`prim_func`、`KernelGelu`、`stackKernel`），0.05 秒检索并填入 270+ 个课程代码母本，避免手敲 30 行代码出错，并利用 `oMLX` Paged KV Cache 加速同题组连续追问。
   - **历年真题同源命中 & 老师讲评口径双显**：内置 2023–2025 历年真题与讲评辨析，自动高亮提示「往年讲评给分口径」与「严格字面复算结果」。
   - **离线图片 OCR 与 VLM 原生看图识题**：支持 macOS 原生 Apple Vision 0.3 秒离线识图转文本，或将架构图/代码截图直传 `Inkling 2 Mini` BF16 视觉编码器解题。
   - **30 页整卷/多页离线拆题排队流水线（防上下文溢出 + 首轮防截断二轮攻坚）**：支持一次性批量导入 30+ 张试卷照片（JPG/PNG/HEIC）、整份多页 PDF 或摄像头空格键连续翻页连拍；先经本机多核 Apple Vision 零显存并行识图，自动跨页拆分为独立单题并挂载公共代码（支持一键对齐干净代码母本与秒级预命中历年真题），再送入 200 题后台队列以每题独立 ~3K 上下文串行验算；内置 **首轮极速档自适应 Token 扩容（单选 2200 / 多选 2600）与触顶零盲猜拦截**，对长推导触及上限题自动高亮标记 **`⚠️ 达上限待重跑`**，支持单题或全卷一键 **`🚀 二轮攻坚重跑超限题（8192 Token 放开上限）`** 与单题插队 **`⚡ 优先算`**。
3. **12 类确定性 Python 公式/代码验算器 + 多选题二阶段定向复核**
   - 自动拦截心算易错题（线程网格维度、SIMT 分支发散与活跃掩码、Shared Memory Bank Conflict、Occupancy 占用率、GEMM 分块访存比、CANN Tiling / 流水线双缓冲计算等），用确定性代码验算兜底。
4. **终极零进程静态兜底页**
   - 内置 [`exam-system/离线急救速查台.html`](./exam-system/离线急救速查台.html) 与 [`exam-system/slides_26fall/课件检索.html`](./exam-system/slides_26fall/课件检索.html)，不启动任何 Python 或模型服务，浏览器双击即可毫秒级检索全部讲义文本、263 道历年真题辨析与 270 个代码母本。

---

## 目录结构

```text
.
├── 启动考场助手.command                        # macOS 双击一键离线启动与模型内存预热脚本
├── 考场操作与应急速查手册.md                    # 考前准备清单、题型答题 SOP 与应急预案
├── 实施方案.md                                # 架构设计、引擎选型与盲测跑分说明
├── GPU架构与编程_2023-2025历年真题与讲评答案.md   # 2023-2025 历年真题汇编与讲评给分口径注释
└── exam-system/
    ├── run.py                                 # 跨平台统一入口（macOS / Windows / Linux）
    ├── app/                                   # 本地离线 Web 工作台前端（含 KaTeX 离线公式渲染）
    ├── src/                                   # Hybrid RAG 服务、12 类确定性验算器与双引擎调度
    ├── books/ & examples/                     # GPU / CUDA / Ascend C 原子事实库与解题代码模板
    ├── data/                                  # 预构建 SQLite 知识库、混合向量索引与代码母本库
    ├── slides_26fall/                         # 讲义双联切页 OCR 文本索引与 SlideTrace 静态检索页
    ├── scripts/                               # 模型一键下载、讲义 Vision 切页 OCR、索引重建与评测脚本
    └── 离线急救速查台.html                      # 零依赖单文件静态急救速查工作台
```

> **说明**：本地大模型权重（`exam-system/models/`，约 20 GB）、运行时缓存（`omlx_cache/`）及原始大体积讲义 PDF / 高清切片图（`slides_26fall/images/`）已通过 `.gitignore` 排除，按下方步骤在本地一键拉取/生成即可。

---

## 快速开始

### 1. 环境准备（macOS Apple Silicon 推荐配置）

建议使用 Python 3.11 / 3.12 创建虚拟环境并安装依赖，同时安装 `llama.cpp`（用于 Embedding 检索编码与 Qwen3-4B 热备引擎）以及 [`oMLX`](https://github.com/jundot/omlx)（用于 `Inkling 2 Mini` 主力多模态推理）：

```bash
# 1. 安装基础工具链 (macOS Homebrew)
brew install python@3.12 llama.cpp

# 2. 创建虚拟环境并安装依赖
cd exam-system
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip numpy huggingface_hub
# 如需启用 Apple Silicon 主力引擎，请将预编译 oMLX wheel (或官方发布包) 安装进 .venv
```

> **Windows / Linux / 纯 `llama.cpp` 模式**：无需安装 `oMLX`，直接在 `exam-system/` 下运行 `python run.py setup` 即可自动配置跨平台 `llama-server`（CUDA / Vulkan / Metal / CPU）与本地 GGUF 模型。

### 2. 下载本地离线模型权重

在联网环境下提前一次性下载好 Embedding 模型、主力 MLX 多模态模型与 GGUF 备胎模型（下载完成后即可全程开启飞行模式断网运行）：

```bash
cd exam-system
# 下载 Embedding 模型 (Qwen3-Embedding-0.6B-Q8_0.gguf) + 备胎模型 (Qwen3-4B) + 主力模型 (Inkling-2-Mini-oQ4e-mtp)
.venv/bin/python scripts/download_all_exam_models.py
```

若仅使用跨平台 `llama.cpp` 模式（不跑 MLX 模型），可运行：

```bash
python run.py download
```

### 3. （可选）本地切分讲义高清幻灯片预览图

仓库已内置完整的讲义 OCR 文本与混合向量检索库，开箱即可检索答题。若你本地有课程合订讲义 PDF（一页上下两张 PPT），可在 macOS 上调用原生 Vision/CoreGraphics 切出 1,422 张高清半页原图供前端弹窗看图核对：

```bash
swift exam-system/scripts/extract_26fall_slides.swift \
  "14周：国科大《GPU架构与编程》讲义（26秋）.pdf" \
  exam-system/slides_26fall
```

### 4. 启动考场助手

- **macOS 一键启动**：在仓库根目录双击 [`启动考场助手.command`](./启动考场助手.command)，或在终端执行：
  ```bash
  ./启动考场助手.command
  ```
- **跨平台命令行启动**：
  ```bash
  python exam-system/run.py
  ```

启动后浏览器会自动打开 `http://127.0.0.1:17640/`（若端口占用会自动顺延）。详细考场答题 SOP 与快捷键请查阅 **[《考场操作与应急速查手册》](./考场操作与应急速查手册.md)**。

---

## 致谢与许可

本项目基于国科大《GPU架构与编程》开源生态构建与扩展，特此致谢：
- **UCAS-Gpu-Arch-Kb-2026**（Wzhongkai）：混合 RAG 底座、12 类 GPU/CUDA/CANN 确定性公式代码验算器与多选题复核框架（MIT License，见 [`exam-system/LICENSE`](./exam-system/LICENSE)）
- **SlideTrace**：macOS Apple Vision 双联讲义切页 OCR 与纯静态课件检索生成管线（见 [`exam-system/slidetrace/LICENSE`](./exam-system/slidetrace/LICENSE)）
- **GPU-Course-Lab**：课程评测基准与代码母本生态参考
- **oMLX** & **Inkling 2 Mini (`mlx-community/Inkling-2-Mini-oQ4e-mtp`)** / **llama.cpp** & **Qwen3**：本地高效离线推理引擎与模型支持

本项目源码遵循 [MIT License](./exam-system/LICENSE)。仓库内涉及的课程相关学习笔记与整理解析仅供个人学习、复习与学术交流参考。
