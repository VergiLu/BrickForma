# BrickForma
Reference artifacts for **BrickForma: Crystallizing LLM Geometric Knowledge into Small Models for Text-to-Brick Assembly**.

BrickForma turns text into rectangular brick placements on a 48³ grid. The paper evaluates raw text-to-brick outputs and reports separate geometric refinement and physical-screening analyses. The paper tables here refer to the `v11-20/main-v3.tex` camera-ready source in the December 11 manuscript export.

| Artifact | Location and scope |
| --- | --- |
| Main benchmark, 525 prompts, three systems | [Paper scores and summary](paper-artifacts/data/20261117/). There are 1,575 scored exports. The 260 bf16 and 265 Q8_0 BrickForma exports are identified in the CSV. The respective input bundles contain [the 265-prompt cohort plus baseline data](Deploy/build/comparison_20261116/BrickMoreComparison_20261116/) and [the supplemental BrickForma exports](Deploy/build/brickmore_A260_20261117/BrickMore_A260_20261117/). BrickNet collision filtering was disabled for the main benchmark. |
| Refined main-benchmark outputs | [Final LDraw files, run manifests and repair decisions](BrickMore_Comparision/BrickMore_refined_20261119/), [scoring inputs](Deploy/build/brickmore_refined525_20261119/BrickMore_Refined525_20261119/) and [metric journals](camera-ready/05-analysis/supporting-data/20261119-refined-scores/). Recovery logs retained as structured records describe cases where a new seed was needed. |
| Separate 525-prompt connectivity diagnostic | [Archived outputs, prompts, manifests and diagnostics](brickmore48_eval_630/). The archive also includes the 105 first-batch prompts. Those 105 records are outside the 525-prompt diagnostic denominator. |
| Earlier 114-prompt comparison and 110-pair audit | [Paper scoring inputs](paper-artifacts/data/level_inputs/) and [archived experiment reports](Results/three_model_comparison_20261111/). The paired results are scoped to the delivered raw/refined pairs. |
| Untuned Qwen3-1.7B, 260 matched prompts | [Paired table](paper-artifacts/data/untuned_qwen_260.csv), [evaluation inputs](Deploy/build/qwen_AB_20261117/QwenComparison_20261117/) and [audit](Results/qwen_analysis_20261117/). The table includes the 180 outputs assigned zero alignment scores. |
| Bootstrap, batch breakdown, collision rates and rollback | [December 11 paper figures and tables](paper-artifacts/camera-ready-20261211/) and [December analysis scripts](camera-ready/05-analysis/20261206-camera-ready-analysis/). The collision-rate analysis groups whole outputs by brick count. |
| Static equilibrium, 525 matched prompts | [Per-layout results, summary, Colab notebook and pinned gravity source](supplement/equilibrium-20261211/) for 525 final BrickForma and 525 BrickGPT layouts. Self-weight LP covers grounding, tipping margin, zero-tension and clutch-assisted equilibrium. |
| Latest StableText2Brick comparison, 525 prompts per system | [Figures and zero-filled scores](camera-ready/525test/04-results/all1575_server_20261211/full525_zero_fill/), [server scoring journals](camera-ready/525test/04-results/all1575_server_20261211/all1575_full/) and [scoring bundle](supplement/stabletext2brick-20261211/scoring-bundle/). This December 11 analysis uses the [official 525-prompt manifest](camera-ready/525test/02-benchmark/manifests/all_525.jsonl) and is separate from the paper's November main benchmark. |
| Earlier StableText2Brick paired subset | [December 10 benchmark and paired scoring bundle](supplement/stabletext2brick-20261210/). |

### Reproduction

Run the following from the repository root with Python 3.11+:

```sh
python scripts/recompute_paper_metrics.py
```

The command recomputes the mean scores, the paired per-level bootstrap intervals, and the model rankings by cohort from the paper CSV. Score inputs, configuration snapshots and pinned environments for rerendering and scoring are in each evaluation bundle. The [evaluation pipeline](Evaluation/pipeline/) implements collision scoring and the three image–text metrics. Each dated bundle supplies its own `setup.sh`, dependency files and launcher. External scorer weights and rendering dependencies are listed in [the evaluation documentation](Evaluation/pipeline/PAPER_EVALUATION_README.md). Archived render manifests are supplied where available. The render cache can be regenerated from the assemblies and the recorded camera settings.

With NumPy and Matplotlib installed, `python camera-ready/05-analysis/figure-scripts/render_full_525.py` reproduces the December 11 figures and the per-prompt and summary tables. The four figures show the observed zero-invalid-placement share, overall means, cumulative score distributions and L1–L5 means. Each system's mean uses all 525 prompts. One unscoreable BrickNet output (`ST2B-train-02-C3`) contributes zero to each of the four means. The zero-invalid-placement figure counts measured zeros only. The 525 BrickForma rows use 456 refined exports and 69 raw fallbacks.

The [static-equilibrium notebook](supplement/equilibrium-20261211/BrickForma_Equilibrium_525_Colab.ipynb) uses the public assembly inputs and the archived gravity source identified in `provenance.json`. The recorded run used SciPy 1.16.3 and HiGHS. The per-layout CSV and summary JSON are included so the paper percentages can also be checked without rerunning the LP.

- [Dataset generators](Train/programs/), [offline voxel-to-brick conversion and audit](Train/algorithms/) and [dataset download tools](Train/tools/).
- [Paper-comparison refinement entry point](brickmore48_tools/pipeline/refine_comparison.py) and its [recovery script](brickmore48_tools/pipeline/regenerate_comparison_failures.py). With NumPy and SciPy installed, run `python brickmore48_tools/pipeline/refine_comparison.py self-check` for the built-in cover and connectivity check. Use a separate `--out` directory for a fresh run.
- [Original multi-seed inference and recovery drivers](brickmore48_tools/pipeline/). [The review-batch inference entry point](brickmore48_tools/pipeline/regenerate_review5.py) accepts explicit `--prompts`, `--model`, `--out` and `--seeds` paths or values. The historical diagnostic driver imports `local_brickgpt/run.py` and `local_brickgpt/single_stud_cover.py` from its original inference environment. That dependency snapshot was unavailable in the publication workspace. The paper-comparison refinement implementation linked above is included with its source. See [the historical tool README](brickmore48_tools/README.md) for the original driver roles.
- [BrickForma checkpoint at the recorded revision](https://huggingface.co/Kyle308666/BrickGPT-Qwen3-1.7B-BrickMore-48/tree/92d1c595f5fe076971cc2633d6844f097a84eef3). The checkpoint is hosted separately.

### Full dataset

The complete 80,000-source-model assets are available through the existing releases. This repository includes the [download manifests, index, generation programs and audit reports](Train/datasets/) and retains their SHA-256 references.

- [40,000 source models, first shard](https://github.com/BuShiGeMenn/BrickMore/releases/tag/ai-a-40000-20261010-v2)
- [40,000 source models, second shard](https://github.com/BuShiGeMenn/BrickMore/releases/tag/ai-b-40000-20261010-v1)
- [Full derived brick-layout release](https://github.com/BuShiGeMenn/BrickMore/releases/tag/lego-retile-ab-80000-20261013-v1)
- [Revised piano subset](https://github.com/BuShiGeMenn/BrickMore/releases/tag/lego-piano-b-supported-1905-20261014-v1)

The archived dataset release accounting is **79,298** geometric passes before the piano replacement and **79,301** after it. The camera-ready manuscript and the model card report **79,322** models and **396,610** caption–layout pairs for fine-tuning. A sample-level training manifest tying that count to the downloadable release was unavailable in the publication workspace. The [dataset status record](Train/datasets/CURRENT_DATASET_STATUS.md) documents the archived release calculation.

[ARTIFACTS.tsv](ARTIFACTS.tsv) records the origin and SHA-256 of each copied artifact. The upstream licenses in the vendored snapshots and hosted datasets apply to their respective materials.
