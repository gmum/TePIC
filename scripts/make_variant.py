"""
make_variant.py — raw evidence jsonl  →  GRPO training / eval jsonl.

Per-channel mode (one row per image × channel):
  python scripts/make_variant.py --input concepts_raw_train.jsonl \
      --output concepts_tag_crop_train.jsonl --system tag --hint crop

Joint mode (one row per image, the policy answers for all top-k channels at once):
  python scripts/make_variant.py --input concepts_raw_train.jsonl \
      --output concepts_joint_crop_train.jsonl --joint --hint crop
  row fields: messages, source_image, original_caption, target_channels [k],
  crop_captions [k], target_channel (= first, for logging), predicted_class, ...
"""
import argparse
import json
import random
from collections import defaultdict

from tepic.prompts import HINT_MODES, SYSTEM_PROMPTS, build_joint_messages, build_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--system", default="tag", choices=list(SYSTEM_PROMPTS))
    ap.add_argument("--hint", required=True, choices=HINT_MODES)
    ap.add_argument("--joint", action="store_true", help="one row per image, all channels at once")
    ap.add_argument("--shuffle_seed", type=int, default=0, help="-1 = keep file order")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.input) if l.strip()]
    out = []
    if a.joint:
        by_img = defaultdict(list)
        for r in rows:
            by_img[r["source_image"]].append(r)
        n_dup = 0
        for src, rs in by_img.items():
            # keep one row per rank (a resumed evidence build can append the same image twice)
            uniq = {}
            for r in sorted(rs, key=lambda r: r["target_channel_rank"]):
                uniq.setdefault(r["target_channel_rank"], r)
            n_dup += len(rs) != len(uniq)
            rs = list(uniq.values())[:4]
            first = rs[0]
            out.append(dict(
                messages=build_joint_messages(rs, a.hint),
                source_image=src,
                original_caption=first["original_caption"],
                predicted_class=first.get("predicted_class", ""),
                intended_class=first.get("intended_class", ""),
                target_channel=first["target_channel"],
                target_channels=[r["target_channel"] for r in rs],
                crop_captions=[r["crop_caption"] for r in rs],
                locations=[r["location"] for r in rs],
            ))
        for r in out:
            r["target_channel_description"] = r["messages"][1]["content"]
        if n_dup:
            print(f"[variant] WARNING: {n_dup} images had duplicated evidence rows -> deduplicated")
    else:
        for r in rows:
            r = dict(r)
            r["messages"] = build_messages(r, a.system, a.hint)
            r["target_channel_description"] = r["messages"][1]["content"]
            out.append(r)

    if a.shuffle_seed >= 0:
        random.Random(a.shuffle_seed).shuffle(out)
    with open(a.output, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"[variant] {len(out)} rows  joint={a.joint} system={'joint' if a.joint else a.system} "
          f"hint={a.hint} -> {a.output}")
    if out:
        print("---- example user message ----\n" + out[0]["messages"][1]["content"])


if __name__ == "__main__":
    main()
