"""Class-balanced flat folder of symlinks c<class>_<k>.jpg from an ImageFolder train split.

  python scripts/sample_train_images.py <train_dir> data/cub/train_imgs 2500
"""
import os
import random
import sys
from collections import defaultdict

from torchvision.datasets import ImageFolder

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
by_class = defaultdict(list)
for path, c in ImageFolder(src).imgs:
    by_class[c].append(path)
rng = random.Random(0)
per_class = max(1, n // len(by_class))
os.makedirs(dst, exist_ok=True)
total = 0
for c, paths in sorted(by_class.items()):
    for j, p in enumerate(rng.sample(paths, min(per_class, len(paths)))):
        os.symlink(os.path.abspath(p), os.path.join(dst, f"c{c:04d}_{j}.jpg"))
        total += 1
print(f"{total} photos from {len(by_class)} classes -> {dst}")
