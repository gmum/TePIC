# TePIC

TePIC explains the channels of an image classifier with short text prompts. For every input image it takes the
four most active channels and writes one prompt per channel, each describing a single visual concept
(texture, color, shape, part, ...). A language model is trained with GRPO so that a text-to-image model
(FLUX.1-schnell), given the prompt, produces images that activate *only* that channel of the classifier.

```
image ──► classifier ──► top-4 channels ──► local evidence (peak location, crop caption)
                                                   │
                         Qwen2.5-7B + LoRA  ◄──────┘
                                │  4 prompts
                                ▼
                  FLUX.1-schnell prototypes ──► purity on the frozen classifier  (reward)
```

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
