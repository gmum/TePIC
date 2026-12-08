"""Prompts -> FLUX prototypes -> ProDG heatmaps and boxes -> figures, for the best checkpoint of a run.

Writes <output_dir>/figures/{clean,heatmaps_classic}, prompts.jsonl, summary.json and cache.pt
(re-render later with --render_only).
"""
import argparse
import glob
import json
import os
import re
import string
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tepic import class_names_path
from tepic.prodg.models import create_backbone_model, create_modified_head

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

SERIF = ["Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L",
         "TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"]
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": SERIF,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

ROW_COLORS = [
    (0.80, 0.11, 0.15),   # crimson
    (0.09, 0.40, 0.75),   # blue
    (0.10, 0.55, 0.25),   # green
    (0.85, 0.45, 0.00),   # orange
    (0.50, 0.25, 0.65),   # purple
    (0.00, 0.55, 0.55),   # teal
]


def row_color(r):
    return np.array(ROW_COLORS[r % len(ROW_COLORS)], dtype=np.float32)






_T2P = TextToPath()


def text_width_pt(s, size, weight="normal", style="normal"):
    prop = FontProperties(family="serif", size=size, weight=weight, style=style)
    w, _, _ = _T2P.get_text_width_height_descent(s, prop, ismath=False)
    return w


def layout_words(words, width_pt, size, line_spacing=1.22):
    """Greedy word wrap. words: [(text, highlighted)] → [[(text, hl, x_pt)]], line height."""
    space = text_width_pt("a a", size) - text_width_pt("aa", size)
    lines, cur, x = [], [], 0.0
    for text, hl in words:
        w = text_width_pt(text, size, weight="bold" if hl else "normal")
        if cur and x + w > width_pt:
            lines.append(cur)
            cur, x = [], 0.0
        cur.append((text, hl, x))
        x += w + space
    if cur:
        lines.append(cur)
    return lines, size * line_spacing


def draw_prompt(ax, prompt, key_words, color, box_w_in, box_h_in,
                max_size=8.0, min_size=4.5, quote=True, highlight=True):
    """Prompt text block fitted into the cell; key words bold + row colour."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    keys = {k.lower().strip(string.punctuation) for k in (key_words or [])}
    toks = prompt.split()
    if quote and toks:
        toks[0], toks[-1] = "“" + toks[0], toks[-1] + "”"
    words = [(t, highlight and t.lower().strip(string.punctuation + "“”") in keys)
             for t in toks]

    w_pt, h_pt = box_w_in * 72.0, box_h_in * 72.0
    size = max_size
    while True:
        lines, lh = layout_words(words, w_pt, size)
        if len(lines) * lh <= h_pt or size <= min_size:
            break
        size -= 0.25
    if len(lines) * lh > h_pt:          
        keep = max(1, int(h_pt // lh))
        lines = lines[:keep]
        last = lines[-1]
        lines[-1] = last[:-1] + [(last[-1][0].rstrip(".,;") + "…", last[-1][1], last[-1][2])]

    total = len(lines) * lh
    y0 = (h_pt + total) / 2.0 - size     
    for li, line in enumerate(lines):
        y = (y0 - li * lh) / h_pt
        for text, hl, x in line:
            ax.text(x / w_pt, y, text, transform=ax.transAxes, fontsize=size,
                    ha="left", va="baseline",
                    color=tuple(color) if hl else "black",
                    fontweight="bold" if hl else "normal")
    return size


def draw_classic(ax, img, hm, box, opt):
    """ProDG look: image (+ jet heat overlay) + yellow rectangle of the largest >thr blob.
    hm: 2-D map in [0,1] (any resolution) or None; box: (x1,y1,x2,y2) as FRACTIONS of the image."""
    H, W = img.shape[:2]
    ax.imshow(img, interpolation="lanczos")
    if hm is not None and opt.classic_style in ("jet", "both"):
        ax.imshow(hm, cmap="jet", alpha=opt.classic_alpha, interpolation="bilinear",
                  extent=(-0.5, W - 0.5, H - 0.5, -0.5), vmin=0, vmax=1)
    if box is not None and opt.classic_style in ("box", "both"):
        from matplotlib.patches import Rectangle
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H, fill=False,
                               edgecolor=(1.0, 1.0, 0.0), linewidth=opt.box_width))
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)


def render_figure(rows, out_base: Path, version: str, opt):
    """rows: list of dicts with keys
         input (uint8 HxWx3), protos [uint8 ...], prompt, classic_in, classic_protos
       version: "clean" | "classic" (ProDG heatmaps + bboxes: classic_in/classic_protos)
    """
    n_rows, n_p = len(rows), max(len(r["protos"]) for r in rows)
    W = opt.fig_width
    gap = opt.gap
    pw = opt.prompt_width
    lab_w = 0.0
    n_img = 1 + n_p
    cell = (W - lab_w - gap * (n_img + 1 - 1) - opt.prompt_pad * 2) / (n_img + pw)
    head_h = opt.header_height if opt.headers else 0.0
    row_h = cell
    H = head_h + n_rows * row_h + (n_rows - 1) * gap

    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")

    def axes_at(x_in, y_top_in, w_in, h_in):
        return fig.add_axes([x_in / W, 1 - (y_top_in + h_in) / H, w_in / W, h_in / H])

    # column x positions
    x_input = lab_w
    x_prompt = x_input + cell + gap + opt.prompt_pad
    x_protos = [x_prompt + pw * cell + opt.prompt_pad + gap + k * (cell + gap) for k in range(n_p)]

    hs = opt.header_size
    if opt.headers:
        def header(x_c, text):
            fig.text(x_c / W, 1 - (head_h * 0.45) / H, text, ha="center", va="center",
                     fontsize=hs)
        header(x_input + cell / 2, "Input image")
        header(x_prompt + pw * cell / 2, "Prompt")
        if opt.header_style == "span":
            x_l, x_r = x_protos[0], x_protos[-1] + cell
            header((x_l + x_r) / 2, "Prototypes")
            y_line = 1 - (head_h * 0.85) / H
            fig.add_artist(plt.Line2D([x_l / W + 0.002, x_r / W - 0.002], [y_line, y_line],
                                      color="black", lw=0.5, transform=fig.transFigure))
        else:
            for k, x in enumerate(x_protos):
                header(x + cell / 2, f"Prototype {k + 1}")

    for r_i, r in enumerate(rows):
        y_top = head_h + r_i * (row_h + gap)
        color = row_color(r_i)
        classic = version == "classic"

        def show(x, img, h=None):
            ax = axes_at(x, y_top, cell, cell)
            if classic:
                hm, box = h if h is not None else (None, None)
                draw_classic(ax, img, hm, box, opt)
            else:
                ax.imshow(img, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(opt.frame)
                s.set_linewidth(0.4)
                s.set_color("#999999")
            return ax

        show(x_input, r["input"], r.get("classic_in") if classic else None)
        ax_t = axes_at(x_prompt, y_top, pw * cell, cell)
        draw_prompt(ax_t, r["prompt"], None, color, pw * cell, cell,
                    max_size=opt.prompt_max_size, min_size=opt.prompt_min_size,
                    quote=opt.quote, highlight=False)
        for k, pimg in enumerate(r["protos"]):
            show(x_protos[k], pimg,
                 ((r.get("classic_protos") if classic else None) or [None] * n_p)[k])

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in opt.formats:
        fig.savefig(f"{out_base}.{ext}", dpi=opt.dpi, facecolor="white",
                    bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)

def display_crop(pil: Image.Image, transform, R: int) -> Image.Image:
    pil = pil.convert("RGB")
    rs = getattr(transform, "resize_size", None)
    cs = getattr(transform, "crop_size", None)
    if rs is not None and cs is not None:           
        rs = rs[0] if isinstance(rs, (list, tuple)) else rs
        cs = cs[0] if isinstance(cs, (list, tuple)) else cs
        short = round(R * rs / cs)
        w, h = pil.size
        s = short / min(w, h)
        pil = pil.resize((max(R, round(w * s)), max(R, round(h * s))), Image.BICUBIC)
    else:                                            
        resize, crop = None, None
        for t in getattr(getattr(transform, "transforms", None), "transforms", []) or []:
            n = type(t).__name__
            if n == "Resize":
                resize = t.size
            elif n == "CenterCrop":
                crop = t.size
        if resize is None:
            return pil.resize((R, R), Image.BICUBIC)
        rsz = resize if isinstance(resize, (list, tuple)) else (resize, resize)
        c = (crop if isinstance(crop, (list, tuple)) else (crop, crop)) if crop else rsz
        if len(rsz) == 1:
            rsz = (rsz[0], rsz[0])
        pil = pil.resize((round(R * rsz[1] / c[1]), round(R * rsz[0] / c[0])), Image.BICUBIC)
    w, h = pil.size
    l, t = (w - R) // 2, (h - R) // 2
    return pil.crop((l, t, l + R, t + R))




def parse_args():
    p = argparse.ArgumentParser()
    src = p.add_argument_group("data / policy")
    src.add_argument("--checkpoint_dir", required=True,
                     help="checkpoint-N with adapter_config.json, or a run dir (latest checkpoint), or BASE")
    src.add_argument("--imagenet_dir", required=True,
                     help="test photos: ImageFolder root (or a flat folder of images); --num_images random "
                          "photos (--sample_seed), top --k_top channels each")
    src.add_argument("--class_names_json", default=str(class_names_path("imagenet")))
    src.add_argument("--concept_variant", required=True,
                     help="SYSTEM:HINT the policy was trained with, e.g. joint:crop (j_base) or joint:crop_attrs (j_attrs)")
    src.add_argument("--output_dir", required=True)
    src.add_argument("--num_images", type=int, default=50)
    src.add_argument("--sample_seed", type=int, default=0)
    src.add_argument("--shard_id", type=int, default=0,
                     help="with --imagenet_dir: process only photos n with n %% num_shards == shard_id "
                          "of the sampled list (idx / seeds stay global, so shards = one big run)")
    src.add_argument("--num_shards", type=int, default=1)
    src.add_argument("--k_top", type=int, default=4, help="channels per image")
    src.add_argument("--base_qwen_model", default="Qwen/Qwen2.5-7B-Instruct")
    src.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    src.add_argument("--max_new_tokens", type=int, default=512)
    src.add_argument("--llm_batch", type=int, default=16, help="prompts generated in parallel")
    src.add_argument("--backbone", default="resnet34")
    src.add_argument("--backbone_weights", default="")
    src.add_argument("--num_classes", type=int, default=1000)
    src.add_argument("--flux_model", default="black-forest-labs/FLUX.1-schnell")
    src.add_argument("--flux_steps", type=int, default=4)
    src.add_argument("--gen_resolution", type=int, default=256)
    src.add_argument("--max_sequence_length", type=int, default=256)
    src.add_argument("--num_prototypes", type=int, default=4)
    src.add_argument("--seed", type=int, default=1234, help="FLUX seed")
    src.add_argument("--device", default="cuda")

    cl = p.add_argument_group("ProDG heatmaps and boxes")
    cl.add_argument("--classic_style", default="both", choices=["box", "jet", "both"])
    cl.add_argument("--classic_alpha", type=float, default=0.4)
    cl.add_argument("--box_thr", type=float, default=0.8, help="ProDG threshold_ratio")
    cl.add_argument("--box_width", type=float, default=1.0, help="bbox line width (pt)")

    fg = p.add_argument_group("figure")
    fg.add_argument("--rows_per_figure", type=int, default=4)
    fg.add_argument("--fig_width", type=float, default=6.875, help="inches; CVPR \\textwidth=6.875, \\linewidth=3.25")
    fg.add_argument("--prompt_width", type=float, default=1.7, help="prompt column width in image cells")
    fg.add_argument("--prompt_pad", type=float, default=0.05, help="inches of air around the prompt column")
    fg.add_argument("--gap", type=float, default=0.03, help="inches between panels")
    fg.add_argument("--display_res", type=int, default=512)
    fg.add_argument("--prompt_max_size", type=float, default=8.0)
    fg.add_argument("--prompt_min_size", type=float, default=4.5)
    fg.add_argument("--no_quote", dest="quote", action="store_false")
    fg.add_argument("--no_headers", dest="headers", action="store_false")
    fg.add_argument("--header_style", default="span", choices=["span", "each"])
    fg.add_argument("--header_size", type=float, default=8.5)
    fg.add_argument("--header_height", type=float, default=0.22)
    fg.add_argument("--frame", action="store_true", help="thin grey frame around images")
    fg.add_argument("--formats", default="pdf,png")
    fg.add_argument("--dpi", type=int, default=300)
    p.add_argument("--render_only", action="store_true",
                   help="skip all models; re-render figures from cache.pt in output_dir")
    a = p.parse_args()
    a.formats = [f.strip() for f in a.formats.split(",") if f.strip()]
    return a

def resolve_adapter(path):
    if path == "BASE":
        return None
    if os.path.isfile(os.path.join(path, "adapter_config.json")):
        return path
    cands = glob.glob(os.path.join(path, "**", "checkpoint-*", "adapter_config.json"), recursive=True)
    if not cands:
        raise FileNotFoundError(f"no LoRA checkpoint (adapter_config.json) under {path}")
    step = lambda q: int(re.search(r"checkpoint-(\d+)", q).group(1))
    best = os.path.dirname(max(cands, key=step))
    print(f"[adapter] {path} -> {best}")
    return best




def generate_prompts(examples, args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_qwen_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_qwen_model,
                                                 torch_dtype=torch.bfloat16).to(args.device).eval()
    adapter = resolve_adapter(args.checkpoint_dir)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
    else:
        print("[policy] base Qwen (no LoRA)")
    B = max(1, args.llm_batch)
    kw = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
    if args.temperature > 0:
        kw.update(do_sample=True, temperature=args.temperature, top_p=0.95)
    else:
        kw.update(do_sample=False)
    # joint concept runs: ONE generation per image answers all its channels (A..D)
    groups = {}
    for ex in examples:
        if "joint_k" in ex:
            groups.setdefault(ex["image_path"], []).append(ex)
    todo = [g[0] for g in groups.values()] if groups else examples

    def assign(ex, comp):
        m = re.search(r"<answer>(.*?)</answer>", comp, re.DOTALL)
        ans = (m.group(1) if m else comp).strip()[:1024]
        if "joint_k" in ex:
            from tepic.prompts import parse_joint
            members = groups[ex["image_path"]]
            parsed = parse_joint(ans, len(members))
            for mem in members:
                tag, text = parsed[mem["joint_k"]] if mem["joint_k"] < len(parsed) else ("", "")
                mem["concept_type"], mem["prompt"], mem["completion"] = tag, text or "a blank grey image", comp
            return
        ex["prompt"], ex["completion"] = ans, comp
        if args.concept_variant:
            from tepic.prompts import strip_tag
            ex["concept_type"], ex["prompt"] = strip_tag(ex["prompt"])

    for b0 in range(0, len(todo), B):
        chunk = todo[b0:b0 + B]
        texts = [tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
                 for ex in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to(args.device)
        torch.manual_seed(args.seed + chunk[0]["idx"])      # reproducible for a fixed batch size
        with torch.no_grad():
            ids = model.generate(**enc, **kw)
        comps = tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, (ex, comp) in enumerate(zip(chunk, comps)):
            assign(ex, comp)
            for mem in (groups[ex["image_path"]] if "joint_k" in ex else [ex]):
                print(f"[llm] {b0 + j + 1}/{len(todo)}  ex{mem['idx']} ch{mem['channel']}: "
                      f"{mem.get('concept_type', '')}: {mem['prompt'][:90]}", flush=True)
    del model
    torch.cuda.empty_cache()


def load_class_names(path, num_classes):
    try:
        d = json.load(open(path))
        off = min(int(k) for k in d)
        return [d.get(str(i + off), f"class {i}").strip().strip('"').strip()
                for i in range(num_classes)]
    except Exception:
        return [f"class {i}" for i in range(num_classes)]


def blip2_caption(processor, model, pil, device):
    inputs = processor(images=pil, return_tensors="pt").to(device, model.dtype)
    out = model.generate(**inputs, max_new_tokens=40)
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip()


@torch.no_grad()
def imagenet_examples(args, bundle, backbone, mod_head):
    """Test photos -> BLIP-2 caption -> top-k channels with local evidence -> chat in the training format
    (built exactly like in build_evidence.py / make_variant.py)."""
    from torchvision.datasets import ImageFolder
    from transformers import Blip2ForConditionalGeneration, Blip2Processor
    from tepic.evidence import ChannelEvidence
    from tepic.prompts import build_joint_messages, build_messages

    c_sys, c_hint = args.concept_variant.split(":")
    print(f"[data] concept variant: system={c_sys} hint={c_hint}")
    names = load_class_names(args.class_names_json, args.num_classes)
    proc = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    blip = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b",
        torch_dtype=torch.float32 if str(args.device) == "cpu" else torch.float16).to(args.device).eval()
    ev = ChannelEvidence(backbone, mod_head, bundle.transform, proc, blip, args.device,
                         k_top=args.k_top, vqa=(c_hint == "crop_attrs"))

    # class sub-folders -> ImageFolder; flat folder (no labels) -> sorted file list with unknown class
    root = Path(args.imagenet_dir)
    if any(d.is_dir() for d in root.iterdir()):
        imgs = ImageFolder(root=str(root)).imgs
    else:
        exts = {".jpeg", ".jpg", ".png", ".webp"}
        imgs = [(str(f), -1) for f in sorted(root.iterdir()) if f.suffix.lower() in exts]
    rng = np.random.default_rng(args.sample_seed)
    pick = sorted(rng.choice(len(imgs), size=min(args.num_images, len(imgs)), replace=False).tolist())
    print(f"[data] {len(pick)} of {len(imgs)} photos in {root} (sample_seed={args.sample_seed}) "
          f"x top-{args.k_top} channels")
    if args.num_shards > 1:
        print(f"[data] shard {args.shard_id}/{args.num_shards}: "
              f"{sum(1 for n in range(len(pick)) if n % args.num_shards == args.shard_id)} photos")
    out = []
    for n, i in enumerate(pick):
        if n % args.num_shards != args.shard_id:
            continue
        path, true_cls = imgs[i]
        pil = Image.open(path).convert("RGB")
        cap = blip2_caption(proc, blip, pil, args.device)
        pred, rows, _ = ev(pil, caption=cap)
        rows = sorted(rows, key=lambda r: r["target_channel_rank"])
        joint_msgs = build_joint_messages(rows, c_hint) if c_sys == "joint" else None
        for r in rows:
            ex = dict(idx=n * args.k_top + r["target_channel_rank"], image_path=path,
                      channel=r["target_channel"], rank=r["target_channel_rank"],
                      caption=cap, cls=names[pred],
                      true_cls=names[true_cls] if true_cls >= 0 else "",
                      evidence={k: v for k, v in r.items() if k.startswith(("crop_", "location"))},
                      messages=joint_msgs or build_messages(r, c_sys, c_hint))
            if joint_msgs:
                ex["joint_k"] = r["target_channel_rank"]
            out.append(ex)
        print(f"[data] {n + 1}/{len(pick)} {Path(path).name} pred={names[pred]} "
              f"chs={[r['target_channel'] for r in rows]} | {cap}")
    del blip
    torch.cuda.empty_cache()
    return out


def compute_classic(examples, args, bundle, backbone, mod_head):
    """FLUX prototypes + ProDG heatmaps / bboxes (in place).

    classic_in / classic_protos = (heat[0,1] float16 at classifier resolution, bbox as image fractions).
    """
    from diffusers import FluxPipeline
    from tepic.heatmaps import classic_heatmap, largest_blob_bbox
    from tepic.prodg.prototypes.purity import purity_argmax

    dev = torch.device(args.device)
    pipe = FluxPipeline.from_pretrained(args.flux_model, torch_dtype=torch.bfloat16).to(dev)
    pipe.set_progress_bar_config(disable=True)
    res = args.gen_resolution
    common = dict(guidance_scale=0.0, max_sequence_length=args.max_sequence_length,
                  output_type="pt", height=res, width=res)
    gen = lambda s: torch.Generator(device=dev).manual_seed(int(s))
    cs = getattr(bundle.transform, "crop_size", [224])
    in_res = int(cs[0] if isinstance(cs, (list, tuple)) else cs)
    mean, std = IMNET_MEAN.to(dev)[None], IMNET_STD.to(dev)[None]

    def hm_box(xn, ch):
        hm = classic_heatmap(backbone, mod_head, xn)[0, ch]
        box = largest_blob_bbox(hm, args.box_thr)
        h = (hm / hm.max().clamp_min(1e-8)).cpu().numpy().astype(np.float16)
        return h, (None if box is None else tuple(v / in_res for v in box))

    with torch.inference_mode():
        for n, ex in enumerate(examples):
            ch, prompt = ex["channel"], ex["prompt"]
            pil = Image.open(ex["image_path"]).convert("RGB")
            img_t = bundle.transform(pil)
            protos, c_protos, purity = [], [], []
            for m in range(args.num_prototypes):
                out = pipe(prompt=[prompt], num_inference_steps=args.flux_steps,
                           generator=gen(args.seed + ex["idx"] * 1000 + m), **common)
                x = out.images[0:1].to(dev, torch.float32)
                protos.append((x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255)
                              .round().astype(np.uint8))
                xn = (F.interpolate(x, (in_res, in_res), mode="bilinear") - mean) / std
                c_protos.append(hm_box(xn, ch))
                purity.append(float(purity_argmax(backbone(xn).float(),
                                                  torch.tensor([ch], device=dev))[0]))
            c_in = hm_box(img_t.unsqueeze(0).to(dev), ch)
            ex.update(protos=protos, classic_protos=c_protos, classic_in=c_in, purity=purity,
                      input=np.array(display_crop(pil, bundle.transform, args.display_res)))
            print(f"[classic] {n + 1}/{len(examples)} ex{ex['idx']} ch{ch} | purity={np.mean(purity):.3f}",
                  flush=True)
    del pipe
    torch.cuda.empty_cache()


def write_summary(examples, out):
    """Run-level numbers to compare training variants (summary.json)."""
    from tepic.prompts import content_words, copy_recall, words
    pur = [float(np.mean(ex["purity"])) for ex in examples]
    nw = [len(words(ex["prompt"])) for ex in examples]
    cp = [copy_recall(ex["prompt"], ex.get("caption", "")) for ex in examples]
    by_img = {}
    for ex in examples:
        by_img.setdefault(ex["image_path"], []).append(ex)
    jac, uniq, dups = [], [], 0
    for exs in by_img.values():
        ps = [e["prompt"].strip().lower() for e in exs]
        dups += len(ps) - len(set(ps))
        ws = [content_words(e["prompt"]) for e in exs]
        for a in range(len(ws)):
            for b in range(a + 1, len(ws)):
                u = ws[a] | ws[b]
                jac.append(len(ws[a] & ws[b]) / len(u) if u else 1.0)
        if exs and "concept_type" in exs[0]:
            uniq.append(len({e["concept_type"] for e in exs}) / len(exs))
    s = dict(n_rows=len(examples), purity_mean=float(np.mean(pur)), purity_std=float(np.std(pur)),
             words_mean=float(np.mean(nw)), caption_copy_recall=float(np.mean(cp)),
             same_image_prompt_jaccard=float(np.mean(jac)) if jac else None,
             same_image_unique_concept_types=float(np.mean(uniq)) if uniq else None,
             duplicate_prompt_rows=dups, duplicate_prompt_rate=dups / max(1, len(examples)))
    if any("concept_type" in ex for ex in examples):
        from collections import Counter
        s["concept_types"] = dict(Counter(ex.get("concept_type", "") or "none" for ex in examples))
    (Path(out) / "summary.json").write_text(json.dumps(s, indent=2))
    print("[summary] " + json.dumps(s))


def render_all(examples, args):
    out = Path(args.output_dir)
    rows = [dict(input=ex["input"], protos=ex["protos"], prompt=ex["prompt"],
                 classic_in=ex.get("classic_in"), classic_protos=ex.get("classic_protos"))
            for ex in examples]
    k = args.rows_per_figure
    versions = (("clean", "clean"), ("classic", "heatmaps_classic"))
    for f_i in range(0, len(rows), k):
        chunk = rows[f_i:f_i + k]
        for version, folder in versions:
            render_figure(chunk, out / "figures" / folder / f"fig_{f_i // k:03d}", version, args)
    print(f"[fig] {int(np.ceil(len(rows) / k))} figures x {len(versions)} versions -> {out / 'figures'}")


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache.pt"

    if args.render_only:
        render_all(torch.load(cache, weights_only=False), args)
        return

    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    dev = torch.device(args.device)
    bundle = create_backbone_model(args.backbone, dev, args.backbone_weights or None, args.num_classes)
    backbone = bundle.backbone.to(torch.float32).eval().to(dev).requires_grad_(False)
    mod_head = create_modified_head(bundle.base_model, args.backbone)

    examples = imagenet_examples(args, bundle, backbone, mod_head)
    print(f"[data] {len(examples)} examples")
    generate_prompts(examples, args)          # Qwen in, Qwen out (frees VRAM for FLUX)
    compute_classic(examples, args, bundle, backbone, mod_head)

    torch.save(examples, cache)               # re-style later with --render_only
    with open(out / "prompts.jsonl", "w") as f:
        for ex in examples:
            f.write(json.dumps({k: ex[k] for k in ("idx", "image_path", "channel", "rank", "cls",
                                                   "true_cls", "caption", "prompt", "purity",
                                                   "completion", "concept_type", "evidence")
                                if k in ex}) + "\n")
    write_summary(examples, out)
    render_all(examples, args)
    print(f"Done -> {out.resolve()}")


if __name__ == "__main__":
    main()
