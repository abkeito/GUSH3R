import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
with redirect_stdout(sys.stderr):
    import infer
    from src.dust3r.inference import inference_recurrent_lighter
    from src.dust3r.utils.camera import pose_encoding_to_camera
    from src.dust3r.utils.geometry import resize_camera_intrinsics
    from src.dust3r.post_process import estimate_focal_knowing_depth
    from metrics import ImageMetrics


def run(entry, evaluate):
    folder = Path(entry).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/gush3r.pth")
    args = parser.parse_args()
    config = yaml.safe_load((folder / "config.yaml").read_text())
    dataset = folder.name
    limit = 4000000 if dataset in ("neuman", "emdb") else 2200000
    flags = SimpleNamespace(
        gs_conf_threshold=1.0,
        bg_mask_threshold=0.005,
        bg_mask_dilation=3,
        bg_voxel_size=0.005,
        bg_gaussian_max=limit,
    )
    with redirect_stdout(sys.stderr), torch.no_grad():
        infer.CHECKPOINT = str(args.checkpoint.resolve())
        model = infer.load_model("cuda", flags).float().eval()
        model.bg_frame_topk = None
        model.skip_inference_render_outputs = True
        metrics = ImageMetrics()
        scores = {}
        for split in config["splits"]:
            rows = evaluate(args.data_root, split, model, metrics)
            for region, values in rows.items():
                if dataset == "multiego":
                    values = [np.mean(values, axis=0)]
                scores.setdefault(region, []).extend(values)
    label = {"neuman": "NeuMan", "emdb": "EMDB", "bedlam": "BEDLAM", "multiego": "Multi-Ego"}[
        dataset
    ]
    for region, values in scores.items():
        p, s, l = np.mean(values, axis=0)
        print(f"{label}  {region}  PSNR {p:.4f}  SSIM {s:.4f}  LPIPS {l:.4f}")


def predict(model, paths, ks=None):
    views = infer.prepare_input([str(p) for p in paths], 512, model.mhmr_img_res)
    for idx, view in enumerate(views):
        for key, value in view.items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                view[key] = value.float()
        if ks is not None:
            k = torch.from_numpy(ks[idx]).unsqueeze(0)
            view["camera_intrinsics"] = k
            view["K_mhmr"] = resize_camera_intrinsics(
                k, *view["img"].shape[-2:], model.mhmr_img_res
            )
    outputs, _ = inference_recurrent_lighter(views, model, "cuda", use_ttt3r=False)
    return outputs


def raster(bg, human, k, pose, hw, black=False):
    rgb, alpha = infer.render_frame(
        infer.merged_tensors(bg, human),
        k,
        pose[:3, :3],
        pose[:3, 3],
        hw,
        "cuda",
        black_background=black,
        return_alpha=True,
    )
    return (rgb * 255).astype(np.uint8), (alpha * 255).clip(0, 255).astype(np.uint8)


def crop_spec(width, height):
    scale = 512 / max(width, height)
    w, h = round(width * scale), round(height * scale)
    x, y = w // 2, h // 2
    dx, dy = (2 * x // 16) * 8, (2 * y // 16) * 8
    if w == h:
        dy = 3 * dx // 4
    return (w, h), (x - dx, y - dy, x + dx, y + dy)


def crop(image, interpolation):
    size, box = crop_spec(*image.size)
    return image.resize(size, interpolation).crop(box)


def target_rgb(path):
    with Image.open(path) as image:
        return np.asarray(
            crop(ImageOps.exif_transpose(image).convert("RGB"), Image.Resampling.BICUBIC)
        )


def get_model_c2ws(outputs: dict) -> list[np.ndarray]:
    return [
        pose_encoding_to_camera(pred["camera_pose"].clone())[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
        for pred in outputs["pred"]
    ]


def estimated_camera_inputs(
    outputs: dict,
    conf_quantile: float = 0.5,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    if not 0.0 <= conf_quantile < 1.0:
        raise ValueError(f"conf_quantile must be in [0, 1), got {conf_quantile}.")

    pts3ds_self = torch.cat([pred["pts3d_in_self_view"] for pred in outputs["pred"]], dim=0)
    b, h, w, _ = pts3ds_self.shape

    confs = []
    for pred in outputs["pred"]:
        conf = pred.get("conf", pred.get("pts3d_conf", pred.get("conf_self")))
        if conf is None:
            confs = []
            break
        if conf.ndim == 4 and conf.shape[-1] == 1:
            conf = conf[..., 0]
        confs.append(conf.reshape(conf.shape[0], h, w))

    if confs:
        conf = torch.cat(confs, dim=0)
        threshold = torch.quantile(conf.reshape(b, -1), conf_quantile, dim=1).view(b, 1, 1, 1)
        pts3ds_self = pts3ds_self.masked_fill(conf[..., None] < threshold, torch.nan)

    pp = torch.tensor([w // 2, h // 2], device=pts3ds_self.device).float().repeat(b, 1)
    focal = estimate_focal_knowing_depth(pts3ds_self, pp, focal_mode="weiszfeld")
    camera_ks = torch.eye(3, device=pts3ds_self.device).unsqueeze(0).repeat(b, 1, 1)
    camera_ks[:, 0, 0] = focal.detach()
    camera_ks[:, 1, 1] = focal.detach()
    camera_ks[:, 0, 2] = pp[:, 0]
    camera_ks[:, 1, 2] = pp[:, 1]
    camera_ks_np = camera_ks.detach().cpu().numpy().astype(np.float32)
    return list(camera_ks_np), [(h, w)] * b
