"""Pick the "best epoch" checkpoint of a (possibly crashed) swift GRPO run.

  python scripts/pick_checkpoint.py runs/j_base_resnet34                  # prints the chosen checkpoint dir
  python scripts/pick_checkpoint.py runs/j_base_resnet34 --mode latest
  python scripts/pick_checkpoint.py runs/j_base_resnet34 --metric rewards/ConceptPurityRaw/mean

Looks at every checkpoint-N under the run dir (all v*-date sub-dirs, so restarts and crashes
are fine), reads the training log (trainer_state.json of the newest checkpoint), and scores
each checkpoint by the metric averaged over the logged steps in (N - window, N].
Default metric = total GRPO reward ('reward'): it already contains purity, sibling penalty,
diversity, length and format, i.e. what the run optimised. Steps before --min_step are skipped
(early checkpoints win on noise). Writes <run>/best_checkpoint.json with the full ranking.
"""
import argparse
import glob
import json
import os
import re
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--metric", default="reward")
    ap.add_argument("--window", type=int, default=50, help="steps averaged before each checkpoint")
    ap.add_argument("--min_step", type=int, default=100)
    ap.add_argument("--mode", default="best", choices=["best", "latest"])
    a = ap.parse_args()

    ckpts = glob.glob(os.path.join(a.run_dir, "**", "checkpoint-*", "adapter_config.json"), recursive=True)
    ckpts = sorted({os.path.dirname(c) for c in ckpts}, key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
    if not ckpts:
        sys.exit(f"[pick] no checkpoints with adapter_config.json under {a.run_dir}")
    step = lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1))
    if a.mode == "latest":
        print(ckpts[-1]); return

    # newest trainer_state.json that exists holds the longest log
    log = []
    for c in reversed(ckpts):
        f = os.path.join(c, "trainer_state.json")
        if os.path.exists(f):
            log = json.load(open(f)).get("log_history", [])
            break
    pts = [(int(r["step"]), float(r[a.metric])) for r in log if "step" in r and a.metric in r]
    if not pts:
        keys = sorted({k for r in log for k in r})
        print(f"[pick] metric '{a.metric}' not in log (keys: {keys[:30]}) -> latest", file=sys.stderr)
        print(ckpts[-1]); return

    ranking = []
    for c in ckpts:
        s = step(c)
        vals = [v for t, v in pts if s - a.window < t <= s]
        if s < a.min_step or not vals:
            continue
        ranking.append({"checkpoint": c, "step": s, "score": sum(vals) / len(vals), "n_logs": len(vals)})
    if not ranking:                       # crashed before min_step: take the latest we have
        best = {"checkpoint": ckpts[-1], "step": step(ckpts[-1]), "score": None, "n_logs": 0}
    else:
        best = max(ranking, key=lambda r: r["score"])
    out = {"metric": a.metric, "window": a.window, "min_step": a.min_step, "best": best,
           "ranking": sorted(ranking, key=lambda r: -(r["score"] or 0)), "all_checkpoints": [step(c) for c in ckpts]}
    json.dump(out, open(os.path.join(a.run_dir, "best_checkpoint.json"), "w"), indent=2)
    print(f"[pick] {a.run_dir}: checkpoints {out['all_checkpoints']} -> best step {best['step']} "
          f"({a.metric}={best['score']})", file=sys.stderr)
    print(best["checkpoint"])


if __name__ == "__main__":
    main()
