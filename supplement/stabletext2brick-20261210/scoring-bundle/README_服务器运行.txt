StableText2Brick L1–L5 三方配对四项测评

本包含 88 条共同提示词、264 个 LDR。每条包含 BrickForma refine、BrickGPT 原始和 BrickNet CollisionOn 各一个。提示词来自官方 test 的 525 条清单。未凑齐三方 LDR 的任务保留在 Provenance/coverage_525.jsonl。

将 Brick_StableText2Brick525_Paired_Four_Scores_20261210.tar.gz 和同名 .sha256 上传至服务器。从上传目录执行：

    sha256sum -c Brick_StableText2Brick525_Paired_Four_Scores_20261210.tar.gz.sha256
    tar -xzf Brick_StableText2Brick525_Paired_Four_Scores_20261210.tar.gz
    cd Brick_StableText2Brick525_Paired_Four_Scores_20261210
    bash setup.sh --offline
    bash run.sh smoke --workers 1
    bash run.sh full --workers 1 --out Results/paired_full

小样本有 6 个模型和 48 张固定视角图。全量按同样的公式计算 P_inv、VQAScore、PE 和 SigLIP2。相同命令与输出目录可续跑。使用 bash run.sh status --watch --out Results/paired_full 查看进度。

环境预检会检查 CUDA、结构碰撞、渲染、以及三套图文权重缓存。找不到已有模型缓存时可按 environment.local.sh.example 指定路径，或把固定快照链接到 Downloads/models/{vqa,pe,siglip2}。联网机可用 python Scripts/fetch.py models --metrics pe 下载缺失指标，或用 python Scripts/fetch.py wheels 下载离线 CPU 依赖。Downloads 整目录转回服务器后重跑离线 setup。断网时用同一条命令续传 .part。

报告为 Results/paired_full/report/report.html，逐件分数在 scores.csv，同提示词分层均值在 paired_by_level.csv。用 bash run.sh export --out Results/paired_full 打包回传。

P_inv 使用 LDR 文件中的零件顺序与 BrickNet 0.1.0 碰撞内核。图文指标沿用八视角协议，对每个模型取视角最高分。BrickGPT 的 Gurobi 和 logit masking 没有可核查的运行记录。结果汇总基于成功配对的子集。
