from __future__ import annotations

import lpips
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


class ImageMetrics:
    def __init__(self):
        self.lpips = lpips.LPIPS(net="vgg").cuda().eval()

    @staticmethod
    def _mask_bbox(mask: np.ndarray, padding: int = 16, min_size: int = 64) -> tuple[slice, slice]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError("No valid pixels in mask.")
        y0, y1 = int(ys.min()) - padding, int(ys.max()) + padding + 1
        x0, x1 = int(xs.min()) - padding, int(xs.max()) + padding + 1

        def expand(lo: int, hi: int, limit: int) -> tuple[int, int]:
            size = hi - lo
            if size < min_size:
                extra = min_size - size
                lo -= extra // 2
                hi += extra - extra // 2
            if lo < 0:
                hi -= lo
                lo = 0
            if hi > limit:
                lo -= hi - limit
                hi = limit
            return max(0, lo), min(limit, hi)

        y0, y1 = expand(y0, y1, mask.shape[0])
        x0, x1 = expand(x0, x1, mask.shape[1])
        return slice(y0, y1), slice(x0, x1)

    def score(self, pred, gt, mask=None, person=False):
        if mask is None:
            p = psnr(gt, pred, data_range=255)
        else:
            if not mask.any():
                raise ValueError("Empty evaluation mask")
            p = psnr(gt[mask], pred[mask], data_range=255)
            if person:
                box = self._mask_bbox(mask)
                pred, gt, mask = pred[box], gt[box], mask[box]
            pred = np.where(mask[..., None], pred, 255)
            gt = np.where(mask[..., None], gt, 255)
        s = ssim(pred, gt, channel_axis=2, data_range=255)

        def tensor(rgb):
            return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().cuda()[None] / 127.5 - 1

        return p, s, self.lpips(tensor(pred), tensor(gt)).item()
