# StableText2Brick L1–L5 | 生成补跑与四项评分

21 类，每类同样 5 个物体，每个物体取从简到详的 5 条官方描述。每模型 525 条，同一英文原文和 job_id，每条固定种子 42。L1–L5 是描述位置。正式范围共 1,575 条任务记录，包含失败记录。

| Level | 每模型目标 | BrickForma 复用 | BrickForma 补跑 | BrickGPT 补跑 | BrickNet 补跑 |
|---|---:|---:|---:|---:|---:|
| L1 | 105 | 19 | 86 | 105 | 105 |
| L2 | 105 | 23 | 82 | 105 | 105 |
| L3 | 105 | 18 | 87 | 105 | 105 |
| L4 | 105 | 19 | 86 | 105 | 105 |
| L5 | 105 | 16 | 89 | 105 | 105 |
| 合计 | 525 | 95 | 430 | 525 | 525 |

正式复用的 95 条首轮原始 TXT、LDR 和 generation.json 已放入 Reuse/BrickForma。每项逐一验证了来源表的三个 SHA-256。历史实验及混合预览结果仍留在原位置。

## 1. 上传和准备

将 .tar.gz 和同名 .sha256 转入服务器任务目录。

~~~bash
sha256sum -c Brick_L1-L5_Generate_and_Score_CollisionOn_20261208.tar.gz.sha256
tar -xzf Brick_L1-L5_Generate_and_Score_CollisionOn_20261208.tar.gz
cd Brick_L1-L5_Generate_and_Score_CollisionOn_20261208
bash run.sh verify
bash run.sh plan
bash setup.sh --offline
~~~

环境检查优先探测旧测评环境和 HF 缓存。路径覆盖示例在 environment.local.sh.example。生成端需要 CUDA BF16、Transformers 4.57.1、PEFT 0.18.0、BrickNet 0.1.0，以及能处理完整模型规模的 Gurobi 许可证。配置和许可证在服务器本地提供。

BrickForma 的 3.45 GB BF16 GGUF 需单独传输。本机文件 `D:\BrickMore\downloads\BrickGPT-Qwen3-1.7B-BrickMore-48\brickmore-bf16.gguf` 放到包内 `Downloads/models/BrickForma/brickmore-bf16.gguf`，也可用 `FORMA_GGUF` 指定服务器已有文件。正式检查接受的 SHA-256 是 `c2c0dc8e8185a0547ba27daa5e6a2a938a133a2bfbe42d629ad1bdb958b27c67`。

为覆盖 BrickNet 可能生成的所有零件，建议在首次生成前把完整碰撞网格 `original-inset.tar.xz` 放到 `Downloads/bricknet/original-inset.tar.xz`。`setup.sh` 会校验并解包，大约占用 1.6 GB。随主包附带的 722 种网格可先做测试。如果有样本用到缺失网格，它会标记为 `collision_uncheckable`。扩展零件的八视角渲染网格由评分入口从同一份官方数据生成。

## 2. 内网服务器缺依赖时

在能联网的机器上按缺失项下载，再通过堡垒机把对应 Downloads 子目录传入服务器。Windows 联网机可直接用 Python 执行。

~~~powershell
python Scripts/assets.py fetch-llama
python Scripts/assets.py fetch-colliders
python Scripts/assets.py fetch-models brickgpt-base bricknet-base bricknet-pt bricknet-sft
python Scripts/assets.py fetch-wheels
python Scripts/fetch.py wheels
python Scripts/fetch.py models --metrics vqa pe siglip2
~~~

- `fetch-llama` 下载 llama.cpp b12359 官方 Ubuntu x86_64 CUDA 12.8 二进制和库。也可使用经 doctor 验证的现有 `LLAMA_SERVER`。
- `fetch-models` 先查 pinned snapshot 或已校验文件。BrickGPT 官方 adapter 已随包交付。下载官方 Llama 底座需要账号已有访问权限，使用联网机的 `HF_TOKEN` 或已有 Hugging Face 登录。
- `assets.py fetch-wheels` 下载 Linux CPython 3.12 的 PEFT、Accelerate、NetworkX、Gurobi 补丁轮子。`fetch.py wheels` 下载结构和渲染端 CPU 轮子。已有可用环境可跳过对应下载。
- 三个评分模型若已在旧环境中可用，直接复用。若 PE 已在旧缓存中但检查未识别，可建立下面的准确快照链接。

~~~bash
mkdir -p Downloads/models
ln -sT /mnt/brickmore-data/brickmore-jrd-20261025/runtime/cache/huggingface/hub/models--timm--PE-Core-bigG-14-448/snapshots/17aa0c25addfa14198fa2ff73d845a22d433432e Downloads/models/pe
bash setup.sh --offline
~~~

下载显示进度、速度和预计剩余时间。断网时重连并按 HTTP Range 续传。手动中断后执行同一命令，续用 `.part`。下载完成后校验哈希。可联网的服务器可用 `bash setup.sh --online`。若缺 PyTorch 或其他 GPU 评分库，可在与服务器同平台的 Linux 环境执行 `bash run.sh fetch pip-plan` 获取评分所需轮子。将轮子装入专用 CUDA Python 环境后在 `environment.local.sh` 指定该解释器。

## 3. 小样本、正式补跑、评分

~~~bash
bash run.sh replay
bash run.sh generate --scope smoke
bash run.sh score --scope smoke

bash run.sh generate --scope strict
bash run.sh status --scope strict
bash run.sh score --scope strict
bash run.sh export strict
~~~

`replay` 在独立目录复跑两条旧 BrickForma 样本，记录结束状态以及 RAW/LDR 哈希是否一致。硬件和并行调度可能影响采样字节。对比保存在 `Results/replay/comparison.json`。如果服务器无法复现同一推理配置，或实验要求全部样本来自同一环境，正式生成和评分都用 `--scope fresh`，BrickForma 也跑全量 525 条。可用 `--system BrickForma`、`--system BrickGPT`、`--system BrickNet` 分别生成。

Smoke 默认每模型 1 条，同一个 job_id。若要测 3 条，在生成和评分命令中都加 `--smoke-count 3`。正式评分等三个系统各有 525 条最终任务记录后开始。可用 `bash run.sh doctor generation` 或 `bash run.sh doctor score` 分步排查。服务器 SSH 会话可能断开时，可在 tmux 会话内运行。

## 4. 输出与口径

- `Results/strict/generation` 保存正式新增生成。中断后执行相同命令。运行配置及输出记录带哈希，已记录的成功与失败均保留。
- BrickForma 保持 BF16 GGUF、Q8 KV、双路、每槽 8704 context、8192 新 token、温度 0.7、top-k 20、top-p 0.9。只解析和导出。
- BrickGPT 使用官方底座和 LoRA，CUDA BF16、Gurobi 和官方 logit masking。保留逐砖拒绝原因和回退重生成计数。
- BrickNet 使用 BF16 Qwen3-1.7B，先合并 PT 再合并 SFT。此版本覆盖原补跑清单的 BrickNet 设置，启用 `collision_filter=true`。在单次种子 42 采样完成并解析后、导出 LDR 前，调用 BrickNet 0.1.0 的 `check_tree` 检查碰撞，沿用其固定连接父件豁免。发生碰撞时保留原始文本和零件索引，标记 `collision_rejected`，该条不导出 LDR。
- 评分沿用 P_inv、VQAScore、PE 和 SigLIP2。P_inv 用文件记录顺序和 BrickNet 0.1.0 碰撞内核。三个图文分数分别在八个固定视角中取最大值。按 L1–L5 汇总，并给出相同 job_id 的三方配对均值。
- 截断和失败保留原结果并计入覆盖率。完整且可解析的 LDR 进入评分，几何碰撞留给 P_inv 度量。每个指标均显示参与评分的样本数。
- HTML 报告在 `Results/strict/scores/report/report.html`。同目录有 `scores.csv`、`by_level.csv`、`paired_by_level.csv` 和 `summary.json`。`export` 包含对应范围的生成和评分日志及结果。脚本不触发关机。
