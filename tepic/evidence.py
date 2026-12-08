"""
evidence.py — image side of the "concept prototypes" setup.

For one image: ResNet prediction, top-k channels (class weight × pooled
activation, the same rule as prodg topk_active_channels), and for EACH channel
local evidence taken from the image itself:

  location      coarse position of the channel's activation peak (3×3 grid)
  crop_caption  BLIP-2 caption of a crop around that peak
  crop_color / crop_texture / crop_shape   short BLIP-2 VQA answers on the crop

Shared by build_evidence.py (training data) and visualize.py
(inference on ImageNet val), so evidence is computed identically in both.
"""
import torch
from PIL import Image

LOC_NAMES = [["upper-left part", "upper part", "upper-right part"],
             ["left part", "center", "right part"],
             ["lower-left part", "lower part", "lower-right part"]]

VQA = {
    "color": "Question: what color is this? Answer:",
    "texture": "Question: what is the texture of this surface? Answer:",
    "shape": "Question: what shape is this? Answer:",
}


def model_view(pil: Image.Image, transform, R: int) -> Image.Image:
    """The exact region the classifier sees (resize + center crop), rendered at R×R."""
    pil = pil.convert("RGB")
    rs, cs = getattr(transform, "resize_size", None), getattr(transform, "crop_size", None)
    if rs is not None and cs is not None:                       # torchvision ImageClassification
        rs = rs[0] if isinstance(rs, (list, tuple)) else rs
        cs = cs[0] if isinstance(cs, (list, tuple)) else cs
        w, h = pil.size
        s = round(R * rs / cs) / min(w, h)
        pil = pil.resize((max(R, round(w * s)), max(R, round(h * s))), Image.BICUBIC)
    else:                                                       # prodg presets: square resize (+crop)
        resize = crop = None
        for t in getattr(getattr(transform, "transforms", None), "transforms", []) or []:
            if type(t).__name__ == "Resize":
                resize = t.size
            elif type(t).__name__ == "CenterCrop":
                crop = t.size
        if resize is None:
            return pil.resize((R, R), Image.BICUBIC)
        r = resize if isinstance(resize, (list, tuple)) else (resize, resize)
        r = (r[0], r[0]) if len(r) == 1 else r
        c = (crop if isinstance(crop, (list, tuple)) else (crop, crop)) if crop else r
        pil = pil.resize((round(R * r[1] / c[1]), round(R * r[0] / c[0])), Image.BICUBIC)
    w, h = pil.size
    l, t = (w - R) // 2, (h - R) // 2
    return pil.crop((l, t, l + R, t + R))


def _clean_answer(s: str) -> str:
    s = s.split("Answer:")[-1].strip().strip(".").strip()
    return s.split("\n")[0][:60]


class ChannelEvidence:
    def __init__(self, backbone, head, transform, blip_proc, blip, device,
                 k_top=4, crop_frac=0.45, view_res=448, vqa=True):
        self.backbone, self.head, self.transform = backbone, head, transform
        self.proc, self.blip, self.device = blip_proc, blip, device
        self.k, self.crop_frac, self.R, self.vqa = k_top, crop_frac, view_res, vqa

    @torch.no_grad()
    def _blip(self, images, prompt=None, max_new_tokens=40):
        if prompt is None:
            inp = self.proc(images=images, return_tensors="pt")
        else:
            inp = self.proc(images=images, text=[prompt] * len(images), return_tensors="pt",
                            padding=True)
        inp = inp.to(self.device, self.blip.dtype)
        out = self.blip.generate(**inp, max_new_tokens=max_new_tokens)
        return [c.strip() for c in self.proc.batch_decode(out, skip_special_tokens=True)]

    def caption(self, pil):
        """Global caption — BLIP-2, 40 new tokens."""
        return self._blip([pil.convert("RGB")], max_new_tokens=40)[0]

    @torch.no_grad()
    def __call__(self, pil: Image.Image, caption: str = None):
        pil = pil.convert("RGB")
        x = self.transform(pil).unsqueeze(0).to(self.device)
        fmap = self.backbone(x).float()
        pred = int(self.head(fmap).argmax(-1).item())
        pooled = torch.relu(self.head.before_linear(fmap)).squeeze(0)
        contrib = self.head.fc_weight[pred] * pooled
        vals, chans = torch.topk(contrib, self.k)
        chans, vals = chans.tolist(), vals.tolist()
        amap = torch.relu(self.head._preprocess_input(fmap))[0]          # [C, h, w]
        h, w = amap.shape[-2:]

        view = model_view(pil, self.transform, self.R)
        crops, rows = [], []
        S = int(self.crop_frac * self.R)
        for rank, (ch, cv) in enumerate(zip(chans, vals)):
            a = amap[ch]
            idx = int(a.flatten().argmax())
            y, xx = idx // w, idx % w
            cy, cx = (y + 0.5) / h * self.R, (xx + 0.5) / w * self.R
            l = int(min(max(cx - S / 2, 0), self.R - S))
            t = int(min(max(cy - S / 2, 0), self.R - S))
            crops.append(view.crop((l, t, l + S, t + S)))
            rows.append(dict(
                target_channel=int(ch), target_channel_rank=rank, channel_contribution=float(cv),
                sibling_channels=[int(c) for c in chans if c != ch],
                location=LOC_NAMES[min(2, int(3 * y / h))][min(2, int(3 * xx / w))],
                peak_yx=[int(y), int(xx)], crop_box=[l, t, l + S, t + S],
            ))
        caps = self._blip(crops, max_new_tokens=30)
        for r, c in zip(rows, caps):
            r["crop_caption"] = c
        if self.vqa:
            for key, q in VQA.items():
                for r, a in zip(rows, self._blip(crops, prompt=q, max_new_tokens=8)):
                    r["crop_" + key] = _clean_answer(a)
        if caption is None:
            caption = self.caption(pil)
        for r in rows:
            r["original_caption"] = caption
        return pred, rows, crops
