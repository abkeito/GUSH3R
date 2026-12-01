from __future__ import annotations
import re
import struct
import tempfile
import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import run
from common import crop_spec, estimated_camera_inputs, get_model_c2ws, predict, raster


def parse_matrices(path: Path, rows: int, cols: int) -> np.ndarray:
    pattern = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    values = np.asarray([float(v) for v in re.findall(pattern, path.read_text())], dtype=np.float32)
    matrix_size = rows * cols
    if values.size % matrix_size:
        raise ValueError(f"{path}: {values.size} values is not divisible by {matrix_size}")
    return values.reshape(-1, rows, cols)


def read_colmap_points3d_binary(path: Path) -> np.ndarray:
    """Read only XYZ from COLMAP points3D.bin."""
    xyz = []
    with path.open("rb") as handle:
        (count,) = struct.unpack("<Q", handle.read(8))
        for _ in range(count):
            values = struct.unpack("<QdddBBBd", handle.read(43))
            xyz.append(values[1:4])
            (track_length,) = struct.unpack("<Q", handle.read(8))
            handle.seek(8 * track_length, 1)
    return np.asarray(xyz, dtype=np.float64)


def prediction_depth_and_confidence(pred: dict) -> tuple[np.ndarray, np.ndarray | None]:
    points = pred["pts3d_in_self_view"].detach().float()
    if points.ndim == 4:
        points = points[0]
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"Unexpected pts3d_in_self_view shape: {tuple(points.shape)}")
    depth = points[..., 2].cpu().numpy().astype(np.float64)
    conf = pred.get("conf_self", pred.get("conf", pred.get("pts3d_conf")))
    if conf is None:
        return depth, None
    conf = conf.detach().float().squeeze()
    if conf.ndim != 2:
        raise ValueError(f"Unexpected confidence shape after squeeze: {tuple(conf.shape)}")
    return depth, conf.cpu().numpy().astype(np.float64)


def sparse_depth_ratios_for_frame(
    points_world: np.ndarray,
    camera_c2w: np.ndarray,
    camera_k: np.ndarray,
    pred: dict,
    confidence_quantile: float = 0.5,
) -> np.ndarray:
    """Return predicted-depth / metric-COLMAP-depth samples for one input frame."""
    depth_pred, confidence = prediction_depth_and_confidence(pred)
    height, width = depth_pred.shape
    w2c = np.linalg.inv(camera_c2w).astype(np.float64)
    points_camera = points_world @ w2c[:3, :3].T + w2c[:3, 3]
    z = points_camera[:, 2]
    front = z > 1e-4
    points_camera, z = points_camera[front], z[front]
    pixels_h = points_camera @ camera_k.astype(np.float64).T
    pixels = pixels_h[:, :2] / pixels_h[:, 2:3]
    x = np.rint(pixels[:, 0]).astype(np.int64)
    y = np.rint(pixels[:, 1]).astype(np.int64)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, z = x[inside], y[inside], z[inside]
    if z.size == 0:
        return np.empty(0, dtype=np.float64)

    # A sparse point behind another point at the same pixel is not a valid
    # visible-depth correspondence. Keep the nearest COLMAP depth per pixel.
    flat = y * width + x
    order = np.lexsort((z, flat))
    flat, x, y, z = flat[order], x[order], y[order], z[order]
    keep = np.r_[True, flat[1:] != flat[:-1]]
    x, y, z = x[keep], y[keep], z[keep]
    sampled_pred = depth_pred[y, x]
    valid = np.isfinite(sampled_pred) & (sampled_pred > 1e-4) & np.isfinite(z) & (z > 1e-4)
    if confidence is not None:
        sampled_conf = confidence[y, x]
        finite_conf = sampled_conf[np.isfinite(sampled_conf)]
        if finite_conf.size:
            threshold = float(np.quantile(finite_conf, confidence_quantile))
            valid &= np.isfinite(sampled_conf) & (sampled_conf >= threshold)
    human_mask = pred.get("msk")
    if human_mask is not None:
        human_mask = human_mask.detach().float().squeeze().cpu().numpy()
        if human_mask.ndim == 2:
            human_mask = cv2.resize(human_mask, (width, height), interpolation=cv2.INTER_LINEAR)
            human_mask = cv2.dilate(
                (human_mask > 0.3).astype(np.uint8),
                np.ones((15, 15), dtype=np.uint8),
            ).astype(bool)
            valid &= ~human_mask[y, x]
    return sampled_pred[valid] / z[valid]


def estimate_colmap_depth_scale(
    points_world: np.ndarray,
    input_c2ws: list[np.ndarray],
    input_ks: list[np.ndarray],
    predictions: list[dict],
) -> float:
    all_ratios = []
    for c2w, camera_k, pred in zip(input_c2ws, input_ks, predictions):
        ratios = sparse_depth_ratios_for_frame(points_world, c2w, camera_k, pred)
        if ratios.size:
            all_ratios.append(ratios)
    if not all_ratios:
        raise ValueError("No valid COLMAP/predicted-depth correspondences")
    ratios = np.concatenate(all_ratios)
    log_ratios = np.log(ratios)
    log_median = float(np.median(log_ratios))
    log_mad = float(np.median(np.abs(log_ratios - log_median)))
    tolerance = max(3.0 * log_mad, 0.05)
    inlier = np.abs(log_ratios - log_median) <= tolerance
    if int(inlier.sum()) < 32:
        raise ValueError(f"Only {int(inlier.sum())} robust COLMAP depth correspondences")
    scale = float(np.exp(np.median(log_ratios[inlier])))
    return scale


def decode_frames(video: Path, indices: list[int]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open {video}")
    decoded = {}
    try:
        for frame_idx in sorted(set(indices)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = capture.read()
            if not ok:
                raise IndexError(f"Could not decode frame {frame_idx} from {video}")
            decoded[frame_idx] = frame
    finally:
        capture.release()
    return decoded


def evaluate(root, split, model, metrics):
    scene = root / split["scene"]

    def load_camera(camera, frames):
        folder = scene / f"cam{camera}"
        video = folder / f"{scene.name}-cam{camera}.mp4"
        return decode_frames(video, frames), parse_matrices(folder / "camera_poses.txt", 4, 4)

    inputs, targets = split["input_frames"], split["target_frames"]
    cam = split["input_camera"]
    src, src_poses = load_camera(cam, inputs)
    tgt, tgt_poses = load_camera(split["target_camera"], targets)
    h, w = src[inputs[0]].shape[:2]
    size, box = crop_spec(w, h)
    k = parse_matrices(scene / f"cam{cam}" / "intrinsic.txt", 3, 3)[0].copy()
    k[:2] *= max(size) / max(w, h)
    k[:2, 2] -= box[:2]
    # The public image loader takes filenames. Only decoded video frames live in this temporary directory.
    with tempfile.TemporaryDirectory() as tmp:

        def frame_path(prefix, idx, frame):
            path = Path(tmp) / f"{prefix}_{idx}.png"
            if not cv2.imwrite(str(path), frame):
                raise OSError(path)
            return path

        sources = [frame_path("input", i, src[i]) for i in inputs]
        initial = predict(model, sources)
        input_ks, _ = estimated_camera_inputs(initial, 0.7)
        del initial
        outputs = predict(model, sources, input_ks)
        poses = get_model_c2ws(outputs)
        points = read_colmap_points3d_binary(scene / "sparse/points3D.bin")
        scale = estimate_colmap_depth_scale(
            points, src_poses[inputs], [k] * len(inputs), outputs["pred"]
        )
        bg = next(
            p["gaussians"] for p in reversed(outputs["pred"]) if p.get("gaussians") is not None
        )
        scores = []
        for pos, (i, j) in enumerate(zip(inputs, targets)):
            target = frame_path("target", j, tgt[j])
            pair = predict(model, [sources[pos], target])
            a, b = get_model_c2ws(pair)
            relative = np.linalg.inv(a) @ b
            gt_relative = np.linalg.inv(src_poses[i]) @ tgt_poses[j]
            direction = relative[:3, 3].copy()
            norm = np.linalg.norm(direction)
            if norm < 1e-8:
                raise ValueError(f"Zero estimated baseline for input {i}, target {j}")
            relative[:3, 3] = direction / norm * float(np.linalg.norm(gt_relative[:3, 3])) * scale
            ks, sizes = estimated_camera_inputs(pair, 0.7)
            del pair
            rgb, alpha = raster(
                bg,
                outputs["pred"][pos].get("human_gaussians"),
                ks[1],
                poses[pos] @ relative,
                sizes[1],
                black=True,
            )
            size, box = crop_spec(tgt[j].shape[1], tgt[j].shape[0])
            image = cv2.resize(tgt[j], size, interpolation=cv2.INTER_AREA)
            gt = cv2.cvtColor(image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2RGB)
            scores.append(metrics.score(rgb, gt, alpha.astype(np.float32) / 255 > 0.01))
    return {"GUSH3R alpha mask": scores}


if __name__ == "__main__":
    run(__file__, evaluate)
