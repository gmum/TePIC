# TePIC: Text-Driven Prototypes for Image Classification

<p align="center">
  <img src="assets/teaser.png" alt="TePIC names the channels behind a prediction and renders each prompt with FLUX" width="100%">
</p>

TePIC explains the channels of an image classifier with short text prompts. For every input image it takes the
top-K channels behind the prediction and writes one prompt per channel, each describing a single visual concept
(texture, color, shape, part, ...). A language model is trained with GRPO so that a text-to-image model
(FLUX.1-schnell), given the prompt, produces images that activate *only* that channel of the classifier. The text
is therefore both the name of the concept and the exact condition that generates its prototypes. The classifier
and the text-to-image model stay frozen.

## Method

<p align="center">
  <img src="assets/method.png" alt="Overview of TePIC" width="100%">
</p>

1. **Channel evidence.** For the top-K channels of the prediction, BLIP-2 captions a crop around each activation peak and the full image.
2. **Concept naming policy.** Qwen2.5-7B + LoRA reads this evidence and samples G completions, each with one prompt per channel.
3. **Generative purity reward.** FLUX.1-schnell renders each prompt and the frozen classifier measures the channel activations at the peak. A prompt is rewarded when its target channel dominates the other channels; rewards are normalized within the group and GRPO updates the LoRA weights.

## Install

```bash
conda create -n tepic python=3.10 && conda activate tepic
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
python scripts/patch_swift.py      # registers the reward hyper-parameters in ms-swift (idempotent)
```

Models are downloaded from the Hugging Face Hub on first use (`HF_TOKEN` in the environment if needed);
set `WANDB_API_KEY` for logging or `REPORT_TO=none` to disable it.

## Pipeline

All steps are plain bash scripts configured by environment variables (see the header of each script).
`BACKBONE` is any model from `tepic/prodg/models/registry.py` (resnet18/34/50, convnext_tiny/small/base/large,
densenet121, swin_v2_s); `VARIANT` is `j_base` (crop caption as evidence) or `j_attrs` (+ color/texture/shape of the crop).

```bash
scripts/01_class_images.sh                                   # FLUX class images + captions
BACKBONE=resnet34 scripts/02_evidence.sh                     # channel evidence
VARIANT=j_base BACKBONE=resnet34 scripts/03_train.sh         # GRPO training, picks the best checkpoint
VARIANT=j_base BACKBONE=resnet34 IMAGES=/data/imagenet/val scripts/04_infer.sh   # prompts, prototypes, figures
```

Fine-grained datasets (CUB, Dogs, Cars) use real training photos and a fine-tuned classifier:

```bash
python scripts/sample_train_images.py /data/cub/train data/cub/train_imgs 2500
export NAME=cub WEIGHTS=model.pth NUM_CLASSES=200 CLASS_NAMES=cub200_2011
IMAGES=data/cub/train_imgs VQA=0 scripts/02_evidence.sh
scripts/03_train.sh
IMAGES=/data/cub/test NUM_IMAGES=100 scripts/04_infer.sh
```

## Layout

```
tepic/
  prompts.py     system prompts, answer parsing, text helpers
  evidence.py    per-channel evidence from the input image
  rewards.py     ms-swift reward plugin (purity, length, copy, distinctness, format)
  heatmaps.py    ProDG heatmaps and boxes
  prodg/         classifier backbones and purity (from ProDG)
scripts/         numbered pipeline steps and helpers
```
