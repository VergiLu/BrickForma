<div align="center">

# BrickForma: Crystallizing LLM Geometric Knowledge into Small Models for Text-to-Brick Assembly

Ruizhe Lu<sup>*</sup>, HuiKai Lin<sup>*</sup>, Zichen Xu<sup>*</sup>, Enze Wu, Shijun Wang, Qian Xiao<br>
Maynooth University

[Dataset](https://huggingface.co/datasets/VergilLLLL/BrickForma-DataSet) · [Model weights](https://huggingface.co/Kyle308666/BrickGPT-Qwen3-1.7B-BrickMore-48) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation)

<img src="docs/brickforma/gallery.jpg" width="100%" alt="Voxel shapes, converted assemblies and refined BrickForma outputs across 21 categories">

</div>

**BrickForma** turns a text description into a sequence of LEGO brick placements using a 1.7B-parameter model. A separate refinement step checks how the bricks connect and can rebuild disconnected layouts.

The gallery covers **21 object categories**. Read each group of three from left to right as **voxel shape → converted assembly → refined prediction** for the same category. Colors encode brick dimensions for visualization only.

## Quick start

Generate a bottle, convert its voxels to bricks and verify the exported model. This CPU example requires no checkpoint or dataset. Use Python 3.11.

```bash
git clone --depth 1 https://github.com/VergiLu/BrickForma.git
cd BrickForma
python -m pip install numpy scipy
python test_pipeline.py
python algorithms/generate.py bottle --out runs/bottle.json
python algorithms/assemble_one.py runs/bottle.json --out runs/bottle
```

Open `runs/bottle/model.ldr` in an LDraw viewer. Inspect `report.json` and `validation.json` for coverage and connectivity. Use a fresh output directory for each run. A failed search returns exit code 2 and labels the output as a draft.

## How BrickForma works

[![Eight stages from parametric voxel programs to a predicted brick birdhouse](docs/brickforma/pipeline.jpg)](docs/brickforma/pipeline.jpg)

1. **Generate shapes.** An LLM writes parametric programs that produce shapes on a 48 × 48 × 48 grid. Each shape receives five descriptions. Symmetry checks identify duplicates.
2. **Convert voxels into bricks.** The converter tiles each layer with 11 basic brick types. It combines greedy placement with exact-cover search, tackling the most constrained cells first.
3. **Check connections.** The green path in the birdhouse traces stud contacts through 12 layers. When a layout is disconnected, a global optimization step searches for a connected arrangement.
4. **Train and predict.** Audited layouts and captions train Qwen3-1.7B with LoRA. The last panel shows a prediction from a new prompt.

## Comparing generated assemblies

[![Dining table, armchair and birdhouse outputs from BrickForma, BrickGPT and BrickNet at five prompt levels](docs/brickforma/comparison.jpg)](docs/brickforma/comparison.jpg)

Each row uses the same prompts across all three systems. Read down the rows to see how changing the description affects the table legs, armrests and roof. BrickForma **before refinement** and [BrickGPT](https://github.com/AvaLovelace1/BrickGPT) appear in yellow. [BrickNet](https://github.com/kulits/BrickNet) retains its original part colors. The camera angle is fixed and each model is scaled individually.

On 525 shared prompts, **331 of 525** raw BrickForma drafts (63.0%) had zero invalid placements. After refinement, **525 of 525** passed that check. This measures placement validity. Physical stability requires separate testing.

## Training

[train.py](train.py) reconstructs the LoRA recipe from the paper. The original training launcher and split manifest were unavailable. This implementation uses Transformers Trainer, masks prompt tokens and evaluates the full validation split. Exact checkpoint reproduction is unverified.

Prepare UTF-8 JSONL with one record per caption. Each record needs a stable `model_id`, a `caption` string and a `placements` string with one brick per line. The model uses YX dimension order. For example, `1x2 (0,0,0)` spans two studs along X. Coordinates are zero-based with Z pointing up. Keep captions for the same shape under the same ID. The loader splits by model ID with a 90/10 target and seed 42.

```bash
python -m pip install -r requirements.txt
python train.py pairs.jsonl --out runs/adapter
```

The default uses one BF16-capable GPU and eight accumulation steps. For eight GPUs, run `torchrun --nproc_per_node=8 train.py pairs.jsonl --out runs/adapter --accumulate 1`. Both settings target an effective batch size of eight. LoRA uses rank 16, alpha 32 and dropout 0.05 across seven projection layers.

## Inference

Install the root requirements and run [infer.py](infer.py). The default model is the externally hosted merged checkpoint at revision `92d1c595`. To use your own adapter, add `--adapter runs/adapter`.

```bash
python infer.py --caption "An oval birdhouse with a curved roof and a front entrance." --out runs/house --refine
python infer.py --sequence runs/house/sequence.txt --out runs/replay --refine --seconds 60
```

The second command replays the raw sequence without loading a language model. Inspect `audit.json` for placement errors and `normalization.json` for clipping or duplicate occupancy. Successful refinement writes `refined.ldr`. Exact coverage refers to the normalized cells. A failed search produces no refined model.

## Evaluation

| Metric | Implementation | Scoring |
| --- | --- | --- |
| Invalid placement rate ↓ | [BrickNet 0.1.0 collision checks](evaluation/structure.py) | Invalid placements divided by part count in LDraw file order |
| VQAScore ↑ | [Qwen2.5-VL-7B](evaluation/evaluate_paper_images.py) | First-token probability of Yes |
| PE ↑ | [PE-Core-bigG](evaluation/evaluate_paper_images.py) | Cosine similarity between image and text embeddings |
| SigLIP2 ↑ | [SigLIP2 giant](evaluation/evaluate_paper_images.py) | Sigmoid of the image-text logit |

The [CPU renderer](evaluation/render.py) produces eight yellow 512 × 512 views at 25° elevation and 45° azimuth intervals. Each image metric takes the best view per prompt and reports the mean across prompts.

Use a separate evaluation environment because training and scoring require different Transformers versions. The commands below use Bash. Meshes and checkpoints are external dependencies.

```bash
python -m pip install -r evaluation/requirements-cpu.txt -r evaluation/requirements-gpu.txt
export BRICKNET_DATA="$PWD/Assets"
python -m bricknet fetch-meshes
```

Create `manifest.jsonl` with one JSON object per line. Paths are relative to the manifest. For the quick start above, use this record.

```json
{"sample_id":"bottle_01","caption":"A bottle","ldr":"runs/bottle/model.ldr"}
```

```bash
python evaluation/prepare.py manifest.jsonl runs/eval
python evaluation/structure.py --input runs/eval/inputs.jsonl --out runs/eval/pinv.jsonl
python evaluation/render.py --input runs/eval/inputs.jsonl --out runs/views
for metric in vqa pe siglip2; do
  python evaluation/evaluate_paper_images.py --metric "$metric" --renders runs/views/renders.jsonl --out "runs/eval/$metric.jsonl"
done
```

Each metric writes per-sample JSONL and a summary. Check coverage before comparing scores. Add `--dry-run` to the image scorer to validate the view manifest and inspect the pinned revision without loading weights.

## Algorithms

| Stage | Source |
| --- | --- |
| Parametric geometry for 21 categories and 48-way symmetry checks | [Geometry](algorithms/geometry.py) · [Canonicalization](algorithms/checks.py) |
| Greedy tiling, minimum-remaining-values search and export checks | [Assembly](algorithms/assembly_pipeline.py) · [Layer cover](algorithms/layer_cover.py) |
| Stud connectivity, exact coverage and flow-based optimization | [Refinement](algorithms/refine.py) |
| Bounded repairs with local additions | [Quality checks](algorithms/quality_core.py) · [Joint cover](algorithms/joint_cover.py) |
| Static equilibrium under assumed loads | [Gravity audit](algorithms/gravity_audit.py) |

Training data, model weights, experiment outputs and mesh libraries are excluded from this release.
