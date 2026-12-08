"""
build_evidence.py — RAW evidence jsonl for concept-prototype training.

Input : images on disk named c<class:04d>_<k>.png (FLUX class images from build_class_images.py,
        or real photos of a fine-grained dataset).
Output: one row per (image, channel) for the top --k_top channels, with
        caption, location, crop caption, crop color/texture/shape, siblings, …
        No chat messages here — make_variant.py turns this file into
        training jsonl for a given hint mode in seconds, without re-running BLIP-2.

Resumable: images already present in --output_file are skipped.

  python scripts/build_evidence.py \
      --image_dir data/flux_imgs/train \
      --reuse_captions data/flux_train.jsonl \
      --output_file data/evidence_resnet34.jsonl
"""
import argparse
import json
import os
import re
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from tepic.prodg.models import create_backbone_model, create_modified_head
from tepic.evidence import ChannelEvidence
from tepic import class_names_path


def load_class_names(path, n):
    try:
        d = json.load(open(path))
        off = min(int(k) for k in d)
        return [d.get(str(i + off), f"class {i}").strip().strip('"').strip() for i in range(n)]
    except Exception:
        return [f"class {i}" for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--reuse_captions", default=None,
                    help="jsonl with source_image + original_caption (skip global BLIP-2 caption)")
    ap.add_argument("--k_top", type=int, default=4)
    ap.add_argument("--crop_frac", type=float, default=0.45)
    ap.add_argument("--no_vqa", action="store_true")
    ap.add_argument("--max_images", type=int, default=0)
    ap.add_argument("--save_crops", default=None, help="optional dir: dump crops for inspection")
    ap.add_argument("--model_name", default="resnet34")
    ap.add_argument("--custom_weights_path", default=None)
    ap.add_argument("--num_classes", type=int, default=1000)
    ap.add_argument("--class_names_json", default=str(class_names_path("imagenet")))
    args = ap.parse_args()

    dev = torch.device("cuda")
    names = load_class_names(args.class_names_json, args.num_classes)
    imgs = sorted(p for p in Path(args.image_dir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if args.max_images:
        imgs = imgs[: args.max_images]

    captions = {}
    if args.reuse_captions and os.path.exists(args.reuse_captions):
        for l in open(args.reuse_captions):
            if l.strip():
                r = json.loads(l)
                captions[os.path.basename(r["source_image"])] = r["original_caption"]
        print(f"[data] reusing {len(captions)} captions from {args.reuse_captions}")

    done = set()
    if os.path.exists(args.output_file):
        done = {json.loads(l)["source_image"] for l in open(args.output_file) if l.strip()}
    todo = [p for p in imgs if str(p) not in done]
    print(f"[data] {len(imgs)} images, {len(done)} done, {len(todo)} to process")

    bundle = create_backbone_model(args.model_name, dev, args.custom_weights_path, args.num_classes)
    backbone = bundle.backbone.to(torch.float32).eval().to(dev).requires_grad_(False)
    head = create_modified_head(bundle.base_model, args.model_name)
    from transformers import Blip2ForConditionalGeneration, Blip2Processor
    proc = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    blip = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16).to(dev).eval()
    ev = ChannelEvidence(backbone, head, bundle.transform, proc, blip, dev,
                         k_top=args.k_top, crop_frac=args.crop_frac, vqa=not args.no_vqa)

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    n_ok = 0
    with open(args.output_file, "a") as f:
        for p in tqdm(todo, desc="evidence"):
            m = re.match(r"c(\d+)_", p.name)
            cls = int(m.group(1)) if m else -1
            pil = Image.open(p).convert("RGB")
            pred, rows, crops = ev(pil, caption=captions.get(p.name))
            n_ok += int(pred == cls)
            for r, crop in zip(rows, crops):
                r.update(source_image=str(p), intended_class=names[cls] if cls >= 0 else "",
                         predicted_class=names[pred], class_idx=cls)
                f.write(json.dumps(r) + "\n")
                if args.save_crops:
                    os.makedirs(args.save_crops, exist_ok=True)
                    crop.save(Path(args.save_crops) / f"{p.stem}_r{r['target_channel_rank']}_ch{r['target_channel']}.jpg")
            f.flush()
    print(f"[done] {len(todo)} images, ResNet top-1 on intended class: {n_ok / max(1, len(todo)):.3f}")


if __name__ == "__main__":
    main()
