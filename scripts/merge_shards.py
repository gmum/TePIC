"""Merge sharded visualize.py outputs (OUT/shard_XX/) into OUT/prompts.jsonl + OUT/summary.json.

  python scripts/merge_shards.py outputs/j_base_resnet34_n1000
Runs without GPU/torch (only json + numpy + tepic.prompts), so the last finishing shard job
can call it, or you can run it locally after rsync. Idempotent: rerun when more shards finish.
Summary fields are identical to visualize.write_summary (+ n_shards, missing shards).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from tepic.prompts import content_words, copy_recall, words


def main():
    out = Path(sys.argv[1])
    shards = sorted(out.glob("shard_*/prompts.jsonl"))
    rows = [json.loads(l) for f in shards for l in open(f) if l.strip()]
    rows.sort(key=lambda r: r["idx"])
    with open(out / "prompts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    pur = [float(np.mean(r["purity"])) for r in rows]
    by_img = {}
    for r in rows:
        by_img.setdefault(r["image_path"], []).append(r)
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
    s = dict(n_rows=len(rows), n_images=len(by_img), n_shards=len(shards),
             purity_mean=float(np.mean(pur)), purity_std=float(np.std(pur)),
             purity_ci95=[float(x) for x in np.percentile(
                 [np.mean(np.random.default_rng(b).choice(pur, len(pur))) for b in range(1000)], [2.5, 97.5])],
             words_mean=float(np.mean([len(words(r["prompt"])) for r in rows])),
             caption_copy_recall=float(np.mean([copy_recall(r["prompt"], r.get("caption", "")) for r in rows])),
             same_image_prompt_jaccard=float(np.mean(jac)) if jac else None,
             same_image_unique_concept_types=float(np.mean(uniq)) if uniq else None,
             duplicate_prompt_rows=dups, duplicate_prompt_rate=dups / max(1, len(rows)))
    if any("concept_type" in r for r in rows):
        s["concept_types"] = dict(Counter(r.get("concept_type", "") or "none" for r in rows))
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print("[merge] " + json.dumps(s))


if __name__ == "__main__":
    main()
