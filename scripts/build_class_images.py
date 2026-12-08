"""Generate FLUX images for the ImageNet training classes and caption them with BLIP-2.

Output: <image_dir>/c<class>_<k>.png  and  <output_file> (jsonl: source_image, original_caption, ...).
Classes with index % 10 == 0 are held out (never used for training).

  python scripts/build_class_images.py --image_dir data/flux_imgs/train --output_file data/flux_train.jsonl
"""
import argparse
import json
import os

import torch
from PIL import Image
from tqdm import tqdm

from tepic import class_names_path
from tepic.prodg.models import create_backbone_model, create_modified_head

PROMPT_TEMPLATES = [
    "a photo of a {}",
    "a close-up photo of a {}",
    "a photo of a {} in its typical environment",
    "a detailed photograph of a {}",
]


def load_class_names(path, n):
    d = json.load(open(path))
    off = min(int(k) for k in d)
    return [d.get(str(i + off), f"class {i}").strip().strip('"').strip() for i in range(n)]


@torch.no_grad()
def caption(processor, model, pil, device):
    inputs = processor(images=[pil], return_tensors="pt").to(device, torch.float16)
    out = model.generate(**inputs, max_new_tokens=40)
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip()


@torch.no_grad()
def predicted_class(backbone, head, tensor, device):
    return int(head(backbone(tensor.unsqueeze(0).to(device))).argmax(-1).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--n_per_class", type=int, default=3)
    ap.add_argument("--max_classes", type=int, default=None)
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--class_names_json", default=str(class_names_path("imagenet")))
    ap.add_argument("--flux_model", default="black-forest-labs/FLUX.1-schnell")
    ap.add_argument("--gen_steps", type=int, default=4)
    ap.add_argument("--gen_res", type=int, default=512)
    ap.add_argument("--flux_batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = load_class_names(args.class_names_json, 1000)
    classes = [c for c in range(1000) if c % 10 != 0][: args.max_classes]
    os.makedirs(args.image_dir, exist_ok=True)

    jobs = []
    for c in classes:
        for k in range(args.n_per_class):
            jobs.append({"cls": c, "prompt": PROMPT_TEMPLATES[k % len(PROMPT_TEMPLATES)].format(names[c]),
                         "path": os.path.join(args.image_dir, f"c{c:04d}_{k}.png"),
                         "seed": args.seed * 1_000_003 + c * 101 + k})
    todo = [j for j in jobs if not os.path.exists(j["path"])]
    print(f"{len(classes)} classes | {len(jobs)} images | {len(todo)} to generate")

    if todo:
        from diffusers import FluxPipeline
        pipe = FluxPipeline.from_pretrained(args.flux_model, torch_dtype=torch.bfloat16).to(device)
        pipe.set_progress_bar_config(disable=True)
        for i in tqdm(range(0, len(todo), args.flux_batch), desc="FLUX"):
            chunk = todo[i:i + args.flux_batch]
            imgs = pipe(prompt=[j["prompt"] for j in chunk],
                        generator=[torch.Generator(device=device).manual_seed(j["seed"]) for j in chunk],
                        num_inference_steps=args.gen_steps, guidance_scale=0.0,
                        height=args.gen_res, width=args.gen_res).images
            for j, im in zip(chunk, imgs):
                im.save(j["path"])
        del pipe
        torch.cuda.empty_cache()

    from transformers import Blip2ForConditionalGeneration, Blip2Processor
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    blip = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16).to(device).eval()
    bundle = create_backbone_model(args.backbone, device, None, 1000)
    backbone = bundle.backbone.to(torch.float32).eval().to(device)
    head = create_modified_head(bundle.base_model, args.backbone)

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w") as f:
        for j in tqdm(jobs, desc="captions"):
            pil = Image.open(j["path"]).convert("RGB")
            pred = predicted_class(backbone, head, bundle.transform(pil), device)
            f.write(json.dumps({"source_image": j["path"], "original_caption": caption(processor, blip, pil, device),
                                "intended_class": names[j["cls"]], "predicted_class": names[pred],
                                "flux_prompt": j["prompt"]}) + "\n")
    print(f"wrote {len(jobs)} rows -> {args.output_file}")


if __name__ == "__main__":
    main()
