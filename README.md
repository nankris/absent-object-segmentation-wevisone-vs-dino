# There is no dog here: WeVisOne-VL vs Grounding DINO

Which model admits that an object is not there, instead of drawing a box anyway?

This is a box-level test, not a comparison of segmentation masks. It was prompted by the [WeVisOne-VL release](https://x.com/HuggingPapers/status/2114349987471470614), which claims an ability to reject absent targets, and by a small [Grounding DINO and SAM 2.1 stack](https://x.com/amirhouieh/status/2127451739708375249).

**Write-up:** *There is no dog here: which model admits it?* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com).

## Question

How often do the models reject annotation-absent objects while still finding present objects?

## Setup

The experiment uses the models, data and settings described below.

## Results

The counts below are from [`results/summary.json`](results/summary.json); the underlying predictions are in [`results/per_query.csv`](results/per_query.csv) and [`results/wevis_full.jsonl`](results/wevis_full.jsonl).

| Model / box threshold | Present hit | Absent rejection | Hard-absent rejection |
|---|---:|---:|---:|
| Grounding DINO / 0.25 | 96/100 (96%) | 68/100 (68%) | 2/30 (6.7%) |
| Grounding DINO / 0.35 | 90/100 (90%) | 79/100 (79%) | 11/30 (36.7%) |
| Grounding DINO / 0.45 | 84/100 (84%) | 86/100 (86%) | 17/30 (56.7%) |
| WeVisOne-VL-2B / single operating point | 87/100 (87%) | 95/100 (95%) | 28/30 (93.3%) |

A present hit requires at least one predicted box with IoU ≥ 0.5 against a ground-truth box of the requested category. A rejection means no parsed box for an absent query. The same 230 queries and the same hit rule were used for both models.

WeVisOne's mean time was 2.83 seconds per query, including image processing and generation; the median was 1.70 seconds. One query took 204.92 seconds on the shared machine. DINO averaged 5.48 seconds per query, including processing and post-processing. Both exclude model loading; these shared-CPU timings are not controlled throughput comparisons. WeVisOne's process recorded a peak RSS of 4,956,220 KiB. Hardware: box CPU (8 vCPU, 4 threads used), no GPU.

![Box-level trade-off on the same queries](results/tradeoff.png)

![Six absent queries, with Grounding DINO and WeVisOne boxes](results/grid_absent.png)

The grid shows DINO at box threshold 0.35 and WeVisOne side by side. A box on an annotation-absent image is not automatically a hallucination: COCO annotations may omit objects, and related categories can be ambiguous. The example grid contains COCO images; see the dataset note below.

Raw measurements: [`results/summary.json`](results/summary.json), [`results/per_query.csv`](results/per_query.csv), [`results/wevis_full.jsonl`](results/wevis_full.jsonl), and the sampled queries in [`results/queries.json`](results/queries.json).

### Models and settings

- [WeVisOne-VL-2B](https://huggingface.co/tencent/WeVisOne-VL-2B), revision `fcf8c8ca7fa481b514005ef591c8b72bed39618a`. The model card tags the weights Apache-2.0. The official code is [Tencent/WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL) (Apache-2.0). This run used the released referring prompt, greedy decoding, a 448 × 448 maximum pixel budget, bfloat16, and at most 128 new tokens. Structured boxes and `none` responses were parsed; the mask decoder was not loaded.
- [Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny), revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`. The model card tags the weights Apache-2.0. The text threshold was fixed at 0.25; box thresholds 0.25, 0.35 and 0.45 were applied to the same forward pass.
- A separate three-query smoke test returned masks using [SAM 2.1 tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny), revision `de431c4043854a71d8101e17995dfe596bf101a5`, tagged Apache-2.0. Transformers warned that a `sam2_video` checkpoint was loaded as `sam2`. Mask quality and compatibility were not verified, and SAM was not run on the full sample. Output: [`results/sam_check.json`](results/sam_check.json).

Software for the reported run: Transformers 5.25.1 and PyTorch 2.15.0+cpu.

### Dataset

Original [COCO val2017](https://cocodataset.org/#download) instance annotations, sampled with seed 42: 100 present and 100 absent queries, plus 30 hard-absent queries selected from related pairs such as asking for a dog in an image annotated with a cat. The 230 queries cover 102 distinct images. Ordinary absent categories were selected from the same supercategory where possible; crowd annotations also count when identifying presence.

COCO annotations are CC BY 4.0. The underlying Flickr images have varied licences. Annotation-based absence is not proof of real absence. Hard negatives are a targeted diagnostic, not a representative sample of all absent prompts. This repository does not ship the COCO image files or the annotation archive; `prepare.py` downloads the sampled images after you provide the official `instances_val2017.json`. The example grid in `results/grid_absent.png` is a results figure that contains six of those images.

## Reproduce

Run commands from the repository root. The following CPU-only analysis rebuilds the summary and trade-off chart from committed predictions; it overwrites those generated files, so use a copy if you want to preserve them:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python analyze.py
python analyze_wevis.py
```

The example grid is rebuilt only if the corresponding images are available. The full inference workflow below requires external data, model weights and the upstream WeVisOne source; it uses CPU and no paid API. Downloading those dependencies requires network access. The reported run did not use a GPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Official COCO val2017 instance annotations (CC BY 4.0):
# https://cocodataset.org/#download
# Place instances_val2017.json in this directory, then:
python prepare.py

# Grounding DINO tiny and WeVisOne-VL-2B weights, local dirs expected by the scripts:
#   models/dino   <- IDEA-Research/grounding-dino-tiny @ a2bb814dd30d776dcf7e30523b00659f4f141c71
#   models/wevis  <- tencent/WeVisOne-VL-2B @ fcf8c8ca7fa481b514005ef591c8b72bed39618a
# Optional SAM smoke test:
#   models/sam    <- facebook/sam2.1-hiera-tiny @ de431c4043854a71d8101e17995dfe596bf101a5

git clone https://github.com/Tencent/WeVisOne-VL.git wevis-src
git -C wevis-src checkout 80ecbdddb9526727c312f2c837d97e0ddf04e01f
pip install -e ./wevis-src

OMP_NUM_THREADS=4 python run.py
python analyze.py
OMP_NUM_THREADS=4 python wevis_run.py --limit 230
python analyze_wevis.py
# optional
OMP_NUM_THREADS=4 python sam_check.py
```

`prepare.py` writes `results/queries.json` and downloads the 102 images into `images/`. `analyze.py` must run after the DINO CSV exists; `analyze_wevis.py` merges the WeVisOne predictions into `results/per_query.csv`, updates `results/summary.json`, and redraws the charts. An early three-query WeVisOne pilot is in `results/wevis_pilot.jsonl`; the DINO three-query pilot is in `results/pilot_dino.csv`.

## Repository layout

- `prepare.py`, `run.py`, `wevis_run.py`, and `sam_check.py`: data preparation and inference.
- `analyze.py` and `analyze_wevis.py`: aggregate predictions and make charts.
- `results/`: sampled queries, predictions, summaries and figures.

## Licences

The experiment code is MIT licensed. The model cards for [WeVisOne-VL-2B](https://huggingface.co/tencent/WeVisOne-VL-2B), [Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny), and [SAM 2.1 tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) state Apache-2.0. COCO annotations are CC BY 4.0; Flickr images have varied licences. Model weights, the annotation archive and source images are not redistributed; the example grid contains image excerpts whose individual redistribution rights require review.

## Caveats

- The sample is small, seed-dependent, and contains correlated queries. There are no confidence intervals.
- Hard negatives were selected rather than sampled to estimate prevalence.
- One WeVisOne present-query response (`orange`, image 366711) was truncated at the 128-token limit. Its parsed boxes still produced a hit at IoU 0.938, but additional boxes may have been omitted.
- All 128 no-box WeVisOne outputs explicitly contained `none`.
- WeVisOne still returned boxes on two of the 30 hard negatives and missed the IoU hit rule on 13 present queries. Saying no more often is not a guarantee of correctness.
- Raising DINO's threshold improved hard-absent rejection from 2/30 to 17/30, while present hits fell from 96/100 to 84/100. Threshold choice matters.
- No mask IoU was measured, and SAM was not run on the full sample.
- Shared-CPU timings are not a controlled throughput comparison.
- The original downloads bypassed TLS certificate verification after a hostname validation failure. The archive MD5 matched the server ETag, which does not authenticate provenance. The preparation script now requires certificate verification.

This repository's experiment code is released under the MIT License. Upstream models, official WeVisOne code, and COCO data keep their own licences.
