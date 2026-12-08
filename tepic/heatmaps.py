"""
heatmaps.py — ProDG-style ("classic") channel heatmaps + rectangular bboxes.

Re-implements, without diffusers/FLUX, exactly what ProDG does in
  ProDG/src/experiments/train_generative.py::get_heatmap
  ProDG/src/prototypes/visualization.py::compute_activation_bbox_generative
so ResNet34 (and every other backbone of prodg/models/registry.py) gets the same
heatmaps/boxes as in the ProDG paper figures:

  concepts = head._preprocess_input(backbone(x))               [B,C,h,w]
  relu     = relu(concepts)
  purity   = relu / ||concepts||_2 over channels                (per pixel)
  magn     = relu / max_hw(relu)                                (per channel)
  heatmap  = purity * magn  -> bilinear upsample to the input size
  bbox     = bounding box of the LARGEST 8-connected blob where heatmap/max > 0.8

`variant` selects the map:
  "prodg"     purity*magnitude   (default, = ProDG)
  "magnitude" relu / max         (plain channel activation map, a.k.a. channel CAM)
  "purity"    relu / ||.||       (cosine share only)
"""
import numpy as np
import torch
import torch.nn.functional as F

VARIANTS = ("prodg", "magnitude", "purity")


@torch.no_grad()
def classic_heatmap(backbone, head, x, variant="prodg", fmap=None):
    """x: normalised batch [B,3,H,W] -> float tensor [B,C,H,W] on x.device (all channels)."""
    if fmap is None:
        fmap = backbone(x)
    concepts = head._preprocess_input(fmap.float())
    relu = F.relu(concepts)
    B, C, h, w = relu.shape
    norms = torch.linalg.norm(concepts, dim=1, keepdim=True)
    purity = relu / (norms + 1e-8)
    ch_max = relu.view(B, C, -1).max(dim=-1).values.view(B, C, 1, 1)
    magnitude = relu / (ch_max + 1e-8)
    hm = {"prodg": purity * magnitude, "magnitude": magnitude, "purity": purity}[variant]
    return F.interpolate(hm, x.shape[-2:], mode="bilinear", align_corners=False)


def largest_blob_bbox(hm, thr=0.8):
    """ProDG compute_activation_bbox_generative for ONE 2-D map (numpy/torch [H,W]).

    Returns (x1, y1, x2, y2) with x2/y2 exclusive (ProDG draws x2-1/y2-1), or None.
    Same semantics as the original BFS (8-connectivity, largest blob, threshold on
    hm/max), but with scipy.ndimage.label so it is fast enough for thousands of boxes.
    """
    from scipy import ndimage
    hm = hm.detach().cpu().numpy() if torch.is_tensor(hm) else np.asarray(hm)
    mx = hm.max()
    if mx <= 1e-8:
        return None
    mask = (hm / mx) > thr
    if not mask.any():
        return None
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == k)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def scale_box(box, src_hw, dst_hw):
    """Rescale an (x1,y1,x2,y2) box between square/rectangular resolutions."""
    if box is None:
        return None
    sy, sx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    x1, y1, x2, y2 = box
    return (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
