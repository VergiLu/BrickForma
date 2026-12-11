StableText2Brick L1–L5 全量 1,575（每模型 525）四项测评

本包覆盖官方 test 全部 525 条提示词 × 3 个系统 = 1,575 条任务，不论是否通过后处理或碰撞过滤均纳入四项测评（P_inv、VQAScore、PE、SigLIP2）：
- BrickForma：525/525（456 refine 通过 + 28 refine 无解回退原始 LDR + 40 截断有效砖块前缀 + 1 含非法 7x2 砖块剔除后保留 112 块有效砖）
- BrickGPT：525/525（全部 525 个交付 output.ldr，含 456 几何通过 + 69 几何未通过）
- BrickNet：524/525 可评 + 1 条无根零件记为 NA（98 碰撞过滤通过 + 214 碰撞拒绝完整树导出 + 190 截断有效前缀树 + 22 语法错前有效前缀树；仅 ST2B-train-02-C3-S42 首行即幻觉未知零件名，0 零件无法建网，保留在 Data/prompt_coverage.jsonl 与 report/coverage_and_scores.csv 中记为 NA）
- 共打包 1574 个可评模型（12592 张八视角图），覆盖 551 种零件的完整碰撞与渲染网格，三方共同可评配对 524/525 条。

将 Brick_StableText2Brick525_All1575_Four_Scores_20261210.tar.gz 和同名 .sha256 上传至服务器数据分区（注意不要传到根分区 /home/jrd）。从上传目录执行：

    df -hT /mnt/brickmore-data
    sha256sum -c Brick_StableText2Brick525_All1575_Four_Scores_20261210.tar.gz.sha256
    tar -xzf Brick_StableText2Brick525_All1575_Four_Scores_20261210.tar.gz
    cd Brick_StableText2Brick525_All1575_Four_Scores_20261210
    bash setup.sh --offline
    bash run.sh smoke --workers 1
    tmux new -s all1575
    bash run.sh full --workers 1 --out Results/all1575_full

小样本共 9 个模型（72 张图），覆盖三方通过、截断/碰撞拒绝以及单零件边界用例。
全量约 1,574 个模型、12,592 张图（RTX 3090 预计约 2–2.5 小时），强烈建议在 tmux 中运行。中断后用相同命令和 --out 目录即可自动校验续跑。
另开终端查看进度：

    bash run.sh status --watch --out Results/all1575_full

若环境预检提示 PE 缓存未找到，可建立已有快照软链后重跑 setup：

    mkdir -p Downloads/models && ln -sT /mnt/brickmore-data/brickmore-jrd-20261025/runtime/cache/huggingface/hub/models--timm--PE-Core-bigG-14-448/snapshots/17aa0c25addfa14198fa2ff73d845a22d433432e Downloads/models/pe && bash setup.sh --offline

报告位于 Results/all1575_full/report/report.html，附带：
- scores.csv（全部 1,574 个已评模型逐件分数）
- coverage_and_scores.csv（全部 1,575 条任务逐条覆盖与分数，含 1 条 NA）
- by_system_level.csv（三系统 L1–L5 全量分层均值）
- by_system_variant.csv（按通过/回退/拒绝/截断状态分组均值）
- paired_by_level.csv（524 条三方共同配对 L1–L5 均值）
- summary.json

完成后打包回传：

    bash run.sh export --out Results/all1575_full

回传 Results/all1575_full-results.tar.gz 和同名 .sha256。
