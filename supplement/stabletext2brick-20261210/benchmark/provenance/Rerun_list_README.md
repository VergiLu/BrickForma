# Brick L1–L5：服务器生成补跑清单

目标：21 类 × 每类 L1–L5 各 5 条，每个系统 525 条英文原文；每条只跑一次，任务种子 42。按新版清单的 job_id 配对，不要把旧版种子 43–46 的输出当作其他描述。当前仅对账，不含模型权重，也未运行生成或评测。

## 主清单
- BrickForma_run_430.jsonl：保留 95 个同口径的旧首轮输出，补跑 430。430 = 420 条没有匹配旧任务 + 1 条旧结果来自 Transformers + 6 条只有 16,384 token 恢复结果 + 3 条重试后仍截断。
- BrickGPT_run_525.jsonl 和 BrickNet_run_525.jsonl：未找到可按新版 job_id、caption、seed 和配置核实的输出。历史 A/B 档案不计入；如果服务器上已有该批产物，先逐项对账再跳过，不要按文件数跳过。
- 同名 CSV 供人工检查；counts_by_level.csv 按层统计；audit_525.csv 给出逐条缺口；BrickForma_existing_102.csv 给出旧产物路径（相对于旧批次目录）、来源及文件 SHA-256。只将 strict_eligible=True 的 95 条导入默认合并。
- 若服务器改用 Transformers、不同量化、不同解码预算或分批协议且不能确认可比性，BrickForma 直接用 all_525.jsonl 同口径全跑，不要混用旧结果。
- 只看能否生成并允许混合来源时，可使用 BrickForma_missing_423_mixed_for_preview.jsonl：保留 102 条，包括 1 条 Transformers 首轮和 6 条较高预算恢复。这份不用于固定口径的主结果。

## 参数与验证
1. 通用：逐行读取 caption 英文原文；保留 prompt_id、job_id、level、seed；按序号用种子，不能只在进程初始化时设一次。旧脚本写死旧清单 SHA 和 525 行断言，服务器入口应显式接收本包清单、按实际行数校验 ID 唯一、固定本包文件 SHA-256，写到新目录。不要直接运行旧的关机或重试脚本。
2. BrickForma：若复用 95 条，复刻 llama.cpp b12359 CUDA、BF16 GGUF（SHA-256 c2c0dc8e8185a0547ba27daa5e6a2a938a133a2bfbe42d629ad1bdb958b27c67）、q8_0 KV、原 48³/no-thinking 指令和 tokenizer；温度 0.7、top-k 20、top-p 0.9、最大 8,192 新 token，旧环境每槽 8,704 context、2 路并行、关闭 prompt cache/context shift；仅解析与导出。不把截断、改种子、增预算或修复结果悄悄并入主实验。先对已有少量样本重放验证，因为硬件/并行差异可能影响输出。
3. BrickGPT：官方 Llama-3.2-1B-Instruct 底座 revision 9213176726f574b556790deb65791e0c5aa438b6（需有权访问）和官方 adapter revision 19737def7bfe5950b2a466825ad7c6d74b7eafe3；CUDA BF16；world_dim=20、temperature=0.6、max_bricks=2000、max_brick_rejections=500、max_regenerations=100，Gurobi/官方 logit masking 开启。先验证权重与求解器，不替换底座。
4. BrickNet：对齐已有论文基线的生成端 collision_filter=false，并在报告中注明。Qwen3-1.7B rev 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e，合并 PT rev 0f75d5e5922234f129a3bb42307c14c685f098f2，再合并 SFT rev 3fe7f4c1eef21955838a0c5222c0c469b4baf644；bricknet 0.1.0、BF16、temp 1.0、top-k 20、top-p 0.95、最大 1,024 新 token。首尝试 seed=42；如沿用原解析/导出重试协议（最多 30 次），将每次实际 seed、tokens、EOS、失败原因单独记录：attempt 从 0 开始，attempt>0 时实际 seed 为 SHA-256(UTF-8(job_id + "|retry|" + str(attempt))) 前 4 字节按无符号大端解释。不要把碰撞检测当作生成阶段过滤，不要将截断误报为完整。
5. 每模型先选 1–3 条做服务器 smoke test。每个 job 输出 generation.json、原始文本和 LDR（如果成功），记录配置、权重/清单哈希、结束状态和真实种子；不覆盖原失败记录。汇总按 job_id 检查每系统各 525 条任务记录、无重复；成功与失败分开汇报。保留原始几何供后续评测，不按碰撞或稳定性挑选样本。先只生成，三套结果齐后再测评；不自动关机。
