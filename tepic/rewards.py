"""ms-swift GRPO reward plugin for TePIC (load with ``swift rlhf --external_plugins tepic/rewards.py``).

Every reward generates FLUX prototypes for the candidate prompts of a GRPO group and scores them on
a frozen classifier (ProDG "purity" of the target channel at its arg-max location).

Registered names (``--reward_funcs``), JOINT mode: one completion = prompts A..D for the top-4
channels of one image:
  concept_set_purity    mean_k [purity(own) - lambda_sib * max purity(other channels)]
  concept_set_length    mean_k band reward on the prompt length (len_min..len_target words)
  concept_set_copy      mean_k anti-copy (instructions, caption 4-gram, region-caption 5-gram)
  concept_set_distinct  the 4 prompts must differ (word Jaccard) and use different concept types
  concept_set_format    <think>...</think><answer>A: type: ...\nB: ...</answer>
  concept_purity_raw    (log only, weight 0) plain purity of the same images
  concept_sibling_leak  (log only, weight 0) max sibling purity of the same images

Hyper-parameters arrive as ``--purity_*`` / ``--concept_*`` CLI flags, which ``scripts/patch_swift.py``
adds to the installed ms-swift (swift injects them into the constructors by name).
"""
import re
from typing import List, Optional

import torch
import torch.nn.functional as F
import PIL.Image
from diffusers import FluxPipeline
from swift.plugin import ORM, orms

from tepic.prodg.models import create_backbone_model
from tepic.prodg.prototypes.purity import purity_argmax
from tepic.prompts import (
    content_words, copy_recall, hint_copy, longest_common_ngram, parse_answer, parse_joint,
    strip_tag, words,
)

try:
    import wandb
except ImportError:
    wandb = None


class PurityChannelReward(ORM):
    """Reward = mean ``purity_argmax`` over M FLUX generations of the same candidate prompt
    (M = purity_num_prototypes_per_prompt).

    Dataset kwargs: target_channel (List[int]), source_image (List[str]), original_caption
    (List[str]); ``trainer_state`` is injected by ms-swift.
    """

    def __init__(
        self,
        purity_model_name: str = "resnet34",
        purity_custom_weights_path: Optional[str] = None,
        purity_num_classes: int = 1000,
        purity_flux_model_id: str = "black-forest-labs/FLUX.1-schnell",
        purity_gen_steps: int = 4,
        purity_guidance_scale: float = 0.0,
        purity_gen_resolution: int = 256,
        purity_num_prototypes_per_prompt: int = 4,
        purity_log_every_n_steps: int = 50,
        purity_log_max_groups: int = 2,
        purity_log_max_total_rows: int = 20,
        purity_shared_seeds: bool = False,
        seed: int = 0,
        device: str = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        self.device = torch.device(device)
        self.gen_steps = int(purity_gen_steps)
        self.guidance_scale = float(purity_guidance_scale)
        self.gen_resolution = int(purity_gen_resolution)
        self.M = max(1, int(purity_num_prototypes_per_prompt))
        self.seed = int(seed)
        # common random numbers: all candidates of one GRPO group share the same M FLUX seeds,
        # so reward differences come from the prompt, not from the noise draw.
        self.shared_seeds = bool(purity_shared_seeds)
        self.log_every_n_steps = int(purity_log_every_n_steps)
        self.log_max_groups = int(purity_log_max_groups)
        self.log_max_total_rows = int(purity_log_max_total_rows)
        self._last_logged_step = -1
        from collections import deque
        self._accumulated_rows = deque(maxlen=self.log_max_total_rows)

        bundle = create_backbone_model(
            purity_model_name,
            self.device,
            purity_custom_weights_path or None,
            purity_num_classes,
        )
        self.backbone = bundle.backbone.to(torch.float32).eval().to(self.device)
        self.backbone.requires_grad_(False)

        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        self.pipe = FluxPipeline.from_pretrained(
            purity_flux_model_id, torch_dtype=compute_dtype
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.transformer.requires_grad_(False)
        self.pipe.vae.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.text_encoder_2.requires_grad_(False)

        print(
            f"[PurityChannelReward] init ok | model={purity_model_name} | "
            f"flux={purity_flux_model_id} | gen_steps={self.gen_steps} | "
            f"M={self.M} | log_every_n_steps={self.log_every_n_steps} | "
            f"log_max_total_rows={self.log_max_total_rows} | "
            f"shared_seeds={self.shared_seeds}"
        )

    def _parse_prompt(self, completion: str) -> str:
        try:
            m = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
            prompt = (m.group(1) if m else completion).strip()
        except Exception:
            prompt = completion.strip()
        return prompt[:1024]

    @torch.no_grad()
    def _group_seeds(self, B, source_images, target_channels, current_step):
        """Seeds [B*M]: identical for the candidates of one group (source_image, target_channel)
        within a step, different between steps."""
        import zlib
        seeds = []
        for i in range(B):
            src = source_images[i] if source_images is not None else f"idx{i}"
            ch = int(target_channels[i])
            for m in range(self.M):
                key = f"{self.seed}|{src}|{ch}|{current_step}|{m}".encode()
                seeds.append(zlib.crc32(key) & 0x7FFFFFFF)
        return seeds

    def _generate(self, prompts_expanded, seeds=None):
        """prompts_expanded has length B*M (each of the B prompts repeated M times). Without a
        shared ``generator`` diffusers draws independent noise per image, so M copies of one
        text give M different images."""
        generator = None
        if seeds is not None:
            generator = [torch.Generator(device=self.device).manual_seed(int(sd)) for sd in seeds]
        images = self.pipe(
            prompt=prompts_expanded,
            generator=generator,
            num_inference_steps=self.gen_steps,
            guidance_scale=self.guidance_scale,
            height=self.gen_resolution,
            width=self.gen_resolution,
            output_type="pt",
        ).images  # [B*M, 3, H, W] w [0,1]
        return images.to(self.device, torch.float32)

    @torch.no_grad()
    def _purity_per_image(self, images, target_channels_expanded):
        imgs_in = F.interpolate(images, (224, 224), mode="bilinear")
        imgs_norm = (imgs_in - self.mean) / self.std
        feats = self.backbone(imgs_norm).to(torch.float32)
        return purity_argmax(feats, target_channels_expanded)  # [B*M]

    def _maybe_log_to_wandb(
        self,
        prompts,                 # len B (jeden prompt per kandydat)
        images_per_candidate,    # [B, M, 3, H, W]
        avg_purity,               # [B]
        target_channels,          # [B]
        source_images,
        original_captions,
        current_step,
        channel_descriptions=None,
    ):
        if wandb is None:
            print("[PurityChannelReward][viz] wandb is not installed -- skipping logging")
            return
        if wandb.run is None:
            print(f"[PurityChannelReward][viz] step={current_step}: wandb.run is None (no active run in this process) -- skipping")
            return
        if source_images is None or original_captions is None:
            print(
                f"[PurityChannelReward][viz] step={current_step}: brak kolumn 'source_image'/'original_caption' "
                f"w kwargs (source_images={'None' if source_images is None else 'OK'}, "
                f"original_captions={'None' if original_captions is None else 'OK'}) -- "
                f"check --remove_unused_columns false and that the dataset has these columns -- skipping"
            )
            return
        if current_step == self._last_logged_step:
            return  # cichy return jest OK -- to normalny przypadek (reward liczony wielokrotnie w tym samym kroku)
        if self.log_every_n_steps <= 0 or (current_step % self.log_every_n_steps != 0):
            return  # cichy return jest OK -- po prostu nie jest to krok logowania

        self._last_logged_step = current_step
        print(f"[PurityChannelReward][viz] step={current_step}: building and logging the purity_prototypes table")

        try:
            self._build_and_log_table(
                prompts, images_per_candidate, avg_purity, target_channels,
                source_images, original_captions, current_step,
                channel_descriptions=channel_descriptions,
            )
            print(f"[PurityChannelReward][viz] step={current_step}: wandb.log(purity_prototypes) OK")
        except Exception as e:
            # a logging failure must not kill training, but it has to be visible in the log
            print(f"[PurityChannelReward][viz] step={current_step}: ERROR while logging to wandb: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

    def _build_and_log_table(
        self, prompts, images_per_candidate, avg_purity, target_channels,
        source_images, original_captions, current_step,
        channel_descriptions=None,
    ):
        # group by (source_image, target_channel); log the candidate with the HIGHEST mean reward
        groups = {}
        for idx, (src, ch) in enumerate(zip(source_images, target_channels.tolist())):
            groups.setdefault((src, ch), []).append(idx)

        columns = ["step", "target_channel", "target_channel_description", "avg_purity", "original_image", "original_caption", "generated_prompt"]
        for m in range(self.M):
            columns.append(f"generated_prototype_{m + 1}")

        # new rows go into a bounded buffer (purity_log_max_total_rows); a wandb.Table logged under
        # the same key REPLACES the previous one, so the whole buffer is logged every time.
        for group_i, ((src, ch), idxs) in enumerate(groups.items()):
            if group_i >= self.log_max_groups:
                break

            best_idx = max(idxs, key=lambda i: avg_purity[i].item())

            try:
                orig_pil = PIL.Image.open(src).convert("RGB")
            except Exception as e:
                print(f"[PurityChannelReward][viz] could not open source_image={src!r}: {e}")
                orig_pil = None
            caption0 = original_captions[best_idx]
            best_prompt = prompts[best_idx]

            row = [
                current_step,
                ch,
                channel_descriptions[best_idx] if channel_descriptions is not None else "",
                float(avg_purity[best_idx].item()),
                wandb.Image(orig_pil) if orig_pil is not None else None,
                caption0,
                best_prompt,
            ]
            for m in range(self.M):
                gen_pil = PIL.Image.fromarray(
                    (images_per_candidate[best_idx, m].clamp(0, 1) * 255)
                    .byte()
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                row.append(wandb.Image(gen_pil))

            self._accumulated_rows.append(row)

        table = wandb.Table(columns=columns)
        for row in self._accumulated_rows:
            table.add_data(*row)

        wandb.log({"purity_prototypes": table})
        print(
            f"[PurityChannelReward][viz] step={current_step}: tabela ma teraz "
            f"{len(self._accumulated_rows)}/{self.log_max_total_rows} wierszy"
        )

    def __call__(self, completions, **kwargs):
        target_channels_raw = kwargs.get("target_channel", None)
        if target_channels_raw is None:
            return [0.0 for _ in completions]

        B = len(completions)
        target_channels = torch.tensor(
            [int(c) for c in target_channels_raw], device=self.device, dtype=torch.long
        )

        prompts = [self._parse_prompt(c) for c in completions]

        # -- expand B prompts -> B*M (M copies of the same text per candidate) --
        prompts_expanded = [p for p in prompts for _ in range(self.M)]
        target_channels_expanded = target_channels.repeat_interleave(self.M)

        trainer_state = kwargs.get("trainer_state", None)
        current_step = int(getattr(trainer_state, "global_step", 0)) if trainer_state is not None else 0
        seeds = None
        if self.shared_seeds:
            seeds = self._group_seeds(B, kwargs.get("source_image"), target_channels.tolist(), current_step)

        images_flat = self._generate(prompts_expanded, seeds=seeds)  # [B*M, 3, H, W]
        purity_flat = self._purity_per_image(images_flat, target_channels_expanded)  # [B*M]

        images_per_candidate = images_flat.view(B, self.M, *images_flat.shape[1:])
        purity_per_candidate = purity_flat.view(B, self.M)          # [B, M]
        avg_purity = purity_per_candidate.mean(dim=1)                # [B] <- to jest zwracany reward

        trainer_state = kwargs.get("trainer_state", None)
        current_step = int(getattr(trainer_state, "global_step", 0)) if trainer_state is not None else 0
        self._maybe_log_to_wandb(
            prompts=prompts,
            images_per_candidate=images_per_candidate,
            avg_purity=avg_purity,
            target_channels=target_channels,
            source_images=kwargs.get("source_image"),
            original_captions=kwargs.get("original_caption"),
            current_step=current_step,
            channel_descriptions=kwargs.get("target_channel_description"),
        )

        return avg_purity.detach().float().cpu().tolist()



# per-batch cache so the log-only rewards report the numbers of the SAME images
_CACHE = {"key": None, "purity": None, "leak": None}


def _key(completions):
    return hash(tuple(completions))


class ConceptPurityReward(PurityChannelReward):

    def __init__(
        self,
        purity_model_name: str = "resnet34",
        purity_custom_weights_path: Optional[str] = None,
        purity_num_classes: int = 1000,
        purity_flux_model_id: str = "black-forest-labs/FLUX.1-schnell",
        purity_gen_steps: int = 4,
        purity_guidance_scale: float = 0.0,
        purity_gen_resolution: int = 256,
        purity_num_prototypes_per_prompt: int = 4,
        purity_log_every_n_steps: int = 50,
        purity_log_max_groups: int = 2,
        purity_log_max_total_rows: int = 20,
        purity_shared_seeds: bool = False,
        concept_sibling_lambda: float = 0.5,
        concept_gate_tau: float = 0.0,
        concept_gen_chunk: int = 16,
        seed: int = 0,
        device: str = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__(
            purity_model_name=purity_model_name,
            purity_custom_weights_path=purity_custom_weights_path,
            purity_num_classes=purity_num_classes,
            purity_flux_model_id=purity_flux_model_id,
            purity_gen_steps=purity_gen_steps,
            purity_guidance_scale=purity_guidance_scale,
            purity_gen_resolution=purity_gen_resolution,
            purity_num_prototypes_per_prompt=purity_num_prototypes_per_prompt,
            purity_log_every_n_steps=purity_log_every_n_steps,
            purity_log_max_groups=purity_log_max_groups,
            purity_log_max_total_rows=purity_log_max_total_rows,
            purity_shared_seeds=purity_shared_seeds,
            seed=seed, device=device, compute_dtype=compute_dtype,
        )
        self.lam = float(concept_sibling_lambda)
        self.gate_tau = float(concept_gate_tau)
        self.gen_chunk = max(1, int(concept_gen_chunk))
        # classifier input size: native eval crop of the backbone (224 for ResNet/ConvNeXt/DenseNet,
        # 256 for Swin-V2-S); custom weights use prodg's 224 preset
        self.in_res = 224
        if not purity_custom_weights_path:
            try:
                from tepic.prodg.models.registry import model_list
                cs = getattr(model_list[purity_model_name][1].transforms(), "crop_size", [224])
                self.in_res = int(cs[0] if isinstance(cs, (list, tuple)) else cs)
            except Exception as e:  # noqa: BLE001
                print(f"[ConceptPurityReward] crop size of {purity_model_name} unknown ({e}) -> 224")
        print(f"[ConceptPurityReward] model={purity_model_name} in_res={self.in_res} "
              f"sibling_lambda={self.lam} gate_tau={self.gate_tau}")

    def _parse_prompt(self, completion: str) -> str:
        return strip_tag(parse_answer(completion))[1]

    @torch.no_grad()
    def _generate(self, prompts_expanded, seeds=None):
        """FLUX in chunks of concept_gen_chunk images (joint mode sends B*K*M = 64-256 at once,
        which does not fit next to the policy). Same images as one big call, same seeds."""
        outs = []
        for i in range(0, len(prompts_expanded), self.gen_chunk):
            sd = None if seeds is None else seeds[i:i + self.gen_chunk]
            outs.append(super()._generate(prompts_expanded[i:i + self.gen_chunk], seeds=sd))
        torch.cuda.empty_cache()
        return torch.cat(outs, 0)

    @torch.no_grad()
    def _backbone_chunked(self, x):
        return torch.cat([self.backbone(x[i:i + 64]).float() for i in range(0, x.shape[0], 64)], 0)

    @torch.no_grad()
    def _scores(self, images, targets, siblings):
        """images [N,3,H,W] in [0,1]; targets [N]; siblings [N,S] (−1 = none)."""
        r_in = getattr(self, "in_res", 224)
        x = (F.interpolate(images, (r_in, r_in), mode="bilinear") - self.mean) / self.std
        feats = self._backbone_chunked(x)                                 # [N, C, h, w]
        N, C, h, w = feats.shape
        ar = torch.arange(N, device=feats.device)
        tmap = feats[ar, targets]                                         # [N, h, w]
        idx = tmap.flatten(1).argmax(1)
        v = feats.permute(0, 2, 3, 1).reshape(N, h * w, C)[ar, idx]       # [N, C] vector at peak
        norm = v.norm(dim=1).clamp_min(1e-8)
        purity = v[ar, targets] / norm
        leak = torch.zeros_like(purity)
        if siblings is not None and siblings.numel():
            sib = siblings.clamp_min(0)
            share = v.gather(1, sib) / norm[:, None]
            share = share.masked_fill(siblings < 0, float("-inf"))
            leak = share.max(1).values.clamp_min(0)
            leak = torch.where(torch.isinf(leak), torch.zeros_like(leak), leak)
        r = purity - self.lam * leak
        if self.gate_tau > 0:
            r = r * torch.tanh(torch.relu(tmap.flatten(1).max(1).values) / self.gate_tau)
        return r, purity, leak

    def __call__(self, completions, **kwargs):
        tc_raw = kwargs.get("target_channel")
        if tc_raw is None:
            return [0.0 for _ in completions]
        B, M = len(completions), self.M
        targets = torch.tensor([int(c) for c in tc_raw], device=self.device)
        sib_raw = kwargs.get("sibling_channels")
        siblings = None
        if sib_raw is not None:
            S = max([len(s or []) for s in sib_raw] + [1])
            siblings = torch.full((B, S), -1, dtype=torch.long, device=self.device)
            for i, s in enumerate(sib_raw):
                if s:
                    siblings[i, :len(s)] = torch.tensor([int(c) for c in s], device=self.device)
            siblings = siblings.repeat_interleave(M, 0)

        prompts = [self._parse_prompt(c) for c in completions]
        prompts = [p if p else "a blank grey image" for p in prompts]
        expanded = [p for p in prompts for _ in range(M)]

        trainer_state = kwargs.get("trainer_state")
        step = int(getattr(trainer_state, "global_step", 0)) if trainer_state is not None else 0
        seeds = None
        if self.shared_seeds:
            seeds = self._group_seeds(B, kwargs.get("source_image"), targets.tolist(), step)

        images = self._generate(expanded, seeds=seeds)
        r, purity, leak = self._scores(images, targets.repeat_interleave(M), siblings)
        reward = r.view(B, M).mean(1)
        _CACHE.update(key=_key(completions),
                      purity=purity.view(B, M).mean(1).cpu().tolist(),
                      leak=leak.view(B, M).mean(1).cpu().tolist())

        self._maybe_log_to_wandb(
            prompts=prompts,
            images_per_candidate=images.view(B, M, *images.shape[1:]),
            avg_purity=purity.view(B, M).mean(1),
            target_channels=targets,
            source_images=kwargs.get("source_image"),
            original_captions=kwargs.get("original_caption"),
            current_step=step,
            channel_descriptions=kwargs.get("target_channel_description"),
        )
        return reward.detach().float().cpu().tolist()


class _CachedLog(ORM):
    field = None

    def __call__(self, completions, **kwargs) -> List[float]:
        if _CACHE["key"] == _key(completions) and _CACHE[self.field] is not None:
            return list(_CACHE[self.field])
        return [float("nan")] * len(completions)


class ConceptPurityRaw(_CachedLog):
    field = "purity"


class ConceptSiblingLeak(_CachedLog):
    field = "leak"


def _len_score(n, lo, t, m):
    """1 inside [lo, t] words, linear to 0 below lo and towards m above t."""
    if n == 0:
        return 0.0
    if n < lo:
        return n / lo
    if n <= t:
        return 1.0
    return max(0.0, 1.0 - (n - t) / max(1, m - t))


# --------------------------------------------------------------------------- #
# JOINT mode: one completion = prompts for all K channels of one image (A..D)
# --------------------------------------------------------------------------- #
_FALLBACK = "a blank grey image"
_KMAX = 4   # answer lines A..D


def _norm_tcs(tcs, n):
    """target_channels per row -> list of int lists, at most 4 (A..D), unique, order kept.
    Robust to a JSON string and to duplicated channels from a re-run evidence build."""
    import json as _json
    if tcs is None:
        return [[0] * _KMAX for _ in range(n)]
    out = []
    for t in tcs:
        if isinstance(t, str):
            t = _json.loads(t)
        seen = []
        for c in (t or []):
            c = int(c)
            if c not in seen:
                seen.append(c)
        out.append(seen[:_KMAX] or [0])
    return out


def _joint(completion, K):
    return parse_joint(parse_answer(completion), K)


class ConceptSetPurity(ConceptPurityReward):
    """Reward = mean over the K prompts of [purity(own channel) − λ_sib · max purity(other K−1)].
    With purity_shared_seeds all candidates of a group share the FLUX noise per (image, k, m)."""

    def __call__(self, completions, **kwargs):
        if kwargs.get("target_channels") is None:
            return [0.0 for _ in completions]
        B, M = len(completions), self.M
        tcs = _norm_tcs(kwargs.get("target_channels"), B)
        K = max(len(t) for t in tcs)
        parsed = [_joint(c, K) for c in completions]
        prompts = [[(parsed[b][k][1] or _FALLBACK) for k in range(K)] for b in range(B)]
        expanded = [prompts[b][k] for b in range(B) for k in range(K) for _ in range(M)]

        targets, sibs = [], []
        for b in range(B):
            chs = [int(c) for c in tcs[b]] + [int(tcs[b][0])] * (K - len(tcs[b]))
            for k in range(K):
                others = [c for j, c in enumerate(chs) if j != k]
                for _ in range(M):
                    targets.append(chs[k])
                    sibs.append(others)
        targets = torch.tensor(targets, device=self.device)
        siblings = torch.tensor(sibs, device=self.device, dtype=torch.long)

        trainer_state = kwargs.get("trainer_state")
        step = int(getattr(trainer_state, "global_step", 0)) if trainer_state is not None else 0
        seeds = None
        if self.shared_seeds:
            import zlib
            srcs = kwargs.get("source_image") or [f"idx{b}" for b in range(B)]
            seeds = [zlib.crc32(f"{self.seed}|{srcs[b]}|{k}|{step}|{m}".encode()) & 0x7FFFFFFF
                     for b in range(B) for k in range(K) for m in range(M)]

        images = self._generate(expanded, seeds=seeds)
        r, purity, leak = self._scores(images, targets, siblings)
        reward = r.view(B, K, M).mean(2).mean(1)
        _CACHE.update(key=_key(completions),
                      purity=purity.view(B, K * M).mean(1).cpu().tolist(),
                      leak=leak.view(B, K * M).mean(1).cpu().tolist())

        # wandb table: one row per image, K columns = first image of each of the K prompts
        M_saved = self.M
        try:
            self.M = K
            self._maybe_log_to_wandb(
                prompts=[" | ".join(f"{'ABCD'[k]}: {parsed[b][k][0]}: {parsed[b][k][1]}" for k in range(K))
                         for b in range(B)],
                images_per_candidate=images.view(B, K, M, *images.shape[1:])[:, :, 0],
                avg_purity=purity.view(B, K * M).mean(1),
                target_channels=torch.tensor([int(t[0]) for t in tcs], device=self.device),
                source_images=kwargs.get("source_image"),
                original_captions=kwargs.get("original_caption"),
                current_step=step,
                channel_descriptions=kwargs.get("target_channel_description"),
            )
        finally:
            self.M = M_saved
        return reward.detach().float().cpu().tolist()


class ConceptSetLength(ORM):
    def __init__(self, concept_len_target: int = 12, concept_len_max: int = 30, concept_len_min: int = 4):
        self.t, self.m, self.lo = int(concept_len_target), int(concept_len_max), int(concept_len_min)

    def __call__(self, completions, **kwargs) -> List[float]:
        tcs = _norm_tcs(kwargs.get("target_channels"), len(completions))
        out = []
        for c, t in zip(completions, tcs):
            ps = _joint(c, len(t))
            out.append(sum(_len_score(len(words(p)), self.lo, self.t, self.m) for _, p in ps) / len(ps))
        return out


class ConceptSetCopy(ORM):
    """Mean over the K prompts: 0 for pasting the instructions or a 4-gram of the caption
    (5-gram of the region caption), else 1 − excess caption-word recall above τ."""

    def __init__(self, concept_copy_tau: float = 0.4):
        self.tau = float(concept_copy_tau)

    def __call__(self, completions, **kwargs) -> List[float]:
        n = len(completions)
        caps = kwargs.get("original_caption") or [""] * n
        crops = kwargs.get("crop_captions") or [[] for _ in range(n)]
        tcs = _norm_tcs(kwargs.get("target_channels"), n)
        out = []
        for c, cap, cr, t in zip(completions, caps, crops, tcs):
            ps = _joint(c, len(t))
            sc = []
            for k, (_, p) in enumerate(ps):
                if not p:
                    sc.append(0.0)
                    continue
                crop = cr[k] if k < len(cr) else ""
                if hint_copy(p) or longest_common_ngram(p, cap) >= 4 or longest_common_ngram(p, crop) >= 5:
                    sc.append(0.0)
                    continue
                excess = (copy_recall(p, cap) - self.tau) / max(1e-6, 1 - self.tau)
                sc.append(1.0 - min(1.0, max(0.0, excess)))
            out.append(sum(sc) / len(sc))
        return out


class ConceptSetDistinct(ORM):
    """0.7·(1 − mean pairwise content-word Jaccard of the K prompts) + 0.3·(distinct types − 1)/(K − 1).
    Empty prompts count as identical to everything."""

    def __call__(self, completions, **kwargs) -> List[float]:
        tcs = _norm_tcs(kwargs.get("target_channels"), len(completions))
        out = []
        for c, t in zip(completions, tcs):
            ps = _joint(c, len(t))
            K = len(ps)
            ws = [content_words(p) for _, p in ps]
            jac = []
            for i in range(K):
                for j in range(i + 1, K):
                    u = ws[i] | ws[j]
                    jac.append(len(ws[i] & ws[j]) / len(u) if u and ws[i] and ws[j] else 1.0)
            tags = {tg for tg, p in ps if tg and p}
            out.append(0.7 * (1 - sum(jac) / max(1, len(jac))) + 0.3 * max(0, len(tags) - 1) / max(1, K - 1))
        return out


class ConceptSetFormat(ORM):
    """1 = one <think> (>= 3 words) + one <answer> holding all K lines with a type tag and text;
    otherwise 0.5 × fraction of valid lines (0 without the think/answer frame)."""
    _PAT = re.compile(r"^<think>(.*?)</think>\s*<answer>.*?</answer>(?![\s\S])", re.DOTALL)

    def __call__(self, completions, **kwargs) -> List[float]:
        tcs = _norm_tcs(kwargs.get("target_channels"), len(completions))
        out = []
        for c, t in zip(completions, tcs):
            c = c.strip()
            m = self._PAT.match(c)
            frame = m is not None and all(c.count(x) == 1 for x in ("<think>", "</think>", "<answer>", "</answer>"))
            ps = _joint(c, len(t))
            ok = sum(1 for tg, p in ps if tg and p) / len(ps)
            if not frame:
                out.append(0.0)
            elif ok == 1.0 and len(words(m.group(1))) >= 3:
                out.append(1.0)
            else:
                out.append(0.5 * ok)
        return out


CONCEPT_ORMS = {
    "concept_set_purity": ConceptSetPurity,
    "concept_set_length": ConceptSetLength,
    "concept_set_copy": ConceptSetCopy,
    "concept_set_distinct": ConceptSetDistinct,
    "concept_set_format": ConceptSetFormat,
    "concept_purity_raw": ConceptPurityRaw,
    "concept_sibling_leak": ConceptSiblingLeak,
}


orms.update(CONCEPT_ORMS)
