"""merge_caches.py OUT — concatenate OUT/shard_*/cache.pt (visualize.py shards) into OUT/cache.pt sorted by idx."""
import glob
import sys

import torch

out = sys.argv[1]
ex = []
for f in sorted(glob.glob(out + "/shard_*/cache.pt")):
    ex += torch.load(f, weights_only=False)
ex.sort(key=lambda e: e["idx"])
torch.save(ex, out + "/cache.pt")
print(f"[merge] {len(ex)} rows from {len(glob.glob(out + '/shard_*/cache.pt'))} shards -> {out}/cache.pt")
