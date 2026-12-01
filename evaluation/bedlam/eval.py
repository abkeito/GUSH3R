from __future__ import annotations
import numpy as np
import torch
from PIL import Image
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import crop, run, target_rgb
from interpolation import interpolate, GaussianOutput

TRANSL_WEIGHT, SHAPE_WEIGHT, MATCH_MAX_COST = 1.0, 0.05, 2.0


def match_people_by_translation(
    source_trans: np.ndarray,
    source_shape: np.ndarray,
    target_trans: np.ndarray,
    target_shape: np.ndarray,
) -> dict[int, int]:
    """Return target human index -> source human index."""
    if len(source_trans) == 0 or len(target_trans) == 0:
        return {}
    shape_dim = min(source_shape.shape[1], target_shape.shape[1])
    costs = TRANSL_WEIGHT * np.linalg.norm(target_trans[:, None] - source_trans[None], axis=-1)
    costs += SHAPE_WEIGHT * np.linalg.norm(
        target_shape[:, None, :shape_dim] - source_shape[None, :, :shape_dim],
        axis=-1,
    )
    pairs = [
        (float(costs[t, s]), int(t), int(s))
        for t in range(costs.shape[0])
        for s in range(costs.shape[1])
    ]
    matches: dict[int, int] = {}
    used_sources = set()
    for cost, target_idx, source_idx in sorted(pairs):
        if cost > MATCH_MAX_COST:
            break
        if target_idx not in matches and source_idx not in used_sources:
            matches[target_idx] = source_idx
            used_sources.add(source_idx)
    return matches


def pred_human_arrays(pred: dict, c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transl_cam = pred["smpl_transl"].detach().float().reshape(-1, 3)
    shape = pred["smpl_shape"].detach().float().reshape(transl_cam.shape[0], -1)
    c2w_t = torch.as_tensor(c2w, device=transl_cam.device, dtype=torch.float32)
    transl_model = transl_cam @ c2w_t[:3, :3].T + c2w_t[:3, 3]
    return transl_model.cpu().numpy(), shape.cpu().numpy()


def concat_humans(humans: list[GaussianOutput]) -> GaussianOutput:
    return GaussianOutput(
        xyz=torch.cat([h.xyz for h in humans], dim=1),
        scaling=torch.cat([h.scaling for h in humans], dim=1),
        rotation=torch.cat([h.rotation for h in humans], dim=1),
        opacity=torch.cat([h.opacity for h in humans], dim=1),
        shs=torch.cat([h.shs for h in humans], dim=1),
        use_rgb=humans[0].use_rgb,
    )


def evaluate(root, split, model, metrics):
    scene = root / split["scene"]
    seq = split["sequence"]
    frames = set(split["input_frames"] + split["target_frames"])
    images = {i: scene / "png" / seq / f"{seq}_{i:04d}.png" for i in frames}
    scores = {"Full": [], "Scene": [], "Human": []}
    matching = pred_human_arrays, match_people_by_translation, concat_humans
    for path, pred in interpolate(model, images, split, *matching):
        gt = target_rgb(path)
        masks = []
        frame = int(path.stem.rsplit("_", 1)[1])
        for person in split["valid_people"][frame]:
            prefix = f"{path.stem}_{person:02d}_"
            folder = scene / "masks" / seq
            with Image.open(folder / (prefix + "body.png")) as image:
                mask = np.asarray(image.convert("L")) > 0
            clothing = folder / (prefix + "clothing.png")
            if clothing.is_file():
                with Image.open(clothing) as image:
                    mask |= np.asarray(image.convert("L")) > 0
            region = np.asarray(crop(Image.fromarray(mask), Image.Resampling.NEAREST))
            if region.any():
                masks.append(region)
        if not masks:
            raise ValueError(f"No valid person masks for {path}")
        scores["Full"].append(metrics.score(pred, gt))
        scores["Scene"].append(metrics.score(pred, gt, ~np.logical_or.reduce(masks)))
        scores["Human"].append(
            np.mean([metrics.score(pred, gt, m, person=True) for m in masks], axis=0)
        )
    return scores


if __name__ == "__main__":
    run(__file__, evaluate)
