from __future__ import annotations

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
from common import get_model_c2ws, estimated_camera_inputs, predict, raster, target_rgb
from src.dust3r.heads.human_gs.blocks.gs_layer import GaussianOutput


def select_source_frame(target_idx: int, input_frames: list[int]) -> int:
    if not input_frames:
        raise ValueError("At least one input frame is required for rendering.")
    return min(input_frames, key=lambda idx: (abs(idx - target_idx), idx > target_idx, idx))


def anchor_rigid_transform(
    source_anchor_c2w: np.ndarray,
    target_anchor_c2w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = (
        target_anchor_c2w[:3, :3].astype(np.float32)
        @ source_anchor_c2w[:3, :3].astype(np.float32).T
    )
    translation = target_anchor_c2w[:3, 3].astype(np.float32) - rotation @ source_anchor_c2w[
        :3, 3
    ].astype(np.float32)
    return rotation.astype(np.float32), translation.astype(np.float32)


def transform_smpl_params_rigid(
    smpl_params: dict[str, torch.Tensor],
    rotation_np: np.ndarray,
    translation_np: np.ndarray,
) -> dict[str, torch.Tensor]:
    device = smpl_params["trans"].device
    dtype = smpl_params["trans"].dtype
    rotation = torch.as_tensor(rotation_np, device=device, dtype=dtype)
    translation = torch.as_tensor(translation_np, device=device, dtype=dtype)
    aligned = dict(smpl_params)
    root_rotmat = axis_angle_to_matrix(smpl_params["root_pose"]).to(device=device, dtype=dtype)
    aligned_root = rotation.unsqueeze(0) @ root_rotmat
    aligned["root_pose"] = matrix_to_axis_angle(aligned_root)
    aligned["trans"] = smpl_params["trans"] @ rotation.T + translation
    return aligned


def transform_c2w_rigid(
    camera_c2w: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    aligned = camera_c2w.astype(np.float32).copy()
    aligned[:3, :3] = rotation.astype(np.float32) @ aligned[:3, :3]
    aligned[:3, 3] = rotation.astype(np.float32) @ aligned[:3, 3] + translation.astype(np.float32)
    return aligned.astype(np.float32)


def smplx_points_model_space(smpl_params: dict[str, torch.Tensor], smplx_mesh) -> torch.Tensor:
    betas = smpl_params["betas"].to(dtype=torch.float32)
    expression = smpl_params.get("expr")
    zero_points = smplx_mesh.get_query_points(
        betas=betas,
        expression=None if expression is None else expression.to(dtype=torch.float32),
    ).points_zero.to(device=betas.device, dtype=torch.float32)
    t_pose, head_posed, _ = smplx_mesh.get_target_transform(smpl_params, return_head=True)
    local_params = dict(smpl_params)
    local_params["head_posed"] = head_posed
    return smplx_mesh.pose_points_from_zero(zero_points, t_pose, smplx_data=local_params)


def make_human_from_params(
    ref_gaussians: GaussianOutput,
    target_smpl_params,
    smplx_mesh,
    source_smpl_params,
) -> GaussianOutput:
    target_points = smplx_points_model_space(target_smpl_params, smplx_mesh).to(dtype=torch.float32)
    source_points = smplx_points_model_space(source_smpl_params, smplx_mesh)
    if source_points.shape != ref_gaussians.xyz.shape or target_points.shape != source_points.shape:
        raise ValueError("Source and target SMPL-X samples must match the human Gaussians")
    xyz = target_points + (ref_gaussians.xyz.float() - source_points)
    return GaussianOutput(
        xyz=xyz,
        scaling=ref_gaussians.scaling.to(dtype=torch.float32),
        rotation=ref_gaussians.rotation.to(dtype=torch.float32),
        opacity=ref_gaussians.opacity.to(dtype=torch.float32),
        shs=ref_gaussians.shs.to(dtype=torch.float32),
        use_rgb=ref_gaussians.use_rgb,
    )


def pred_smpl_params(pred: dict, human_idx: int, c2w: np.ndarray) -> dict[str, torch.Tensor]:
    rot = pred["smpl_rotmat"].detach().float().reshape(-1, 53, 3, 3)[human_idx]
    c2w_t = torch.as_tensor(c2w, device=rot.device, dtype=torch.float32)
    trans_cam = pred["smpl_transl"].detach().float().reshape(-1, 3)[human_idx]
    params = {
        "betas": pred["smpl_shape"]
        .detach()
        .float()
        .reshape(-1, pred["smpl_shape"].shape[-1])[human_idx]
        .unsqueeze(0),
        "root_pose": matrix_to_axis_angle((c2w_t[:3, :3] @ rot[0]).unsqueeze(0)),
        "body_pose": matrix_to_axis_angle(rot[1:22]).unsqueeze(0),
        "lhand_pose": matrix_to_axis_angle(rot[22:37]).unsqueeze(0),
        "rhand_pose": matrix_to_axis_angle(rot[37:52]).unsqueeze(0),
        "jaw_pose": matrix_to_axis_angle(rot[52].unsqueeze(0)),
        "expr": torch.zeros((1, 10), device=rot.device, dtype=torch.float32),
        "leye_pose": torch.zeros((1, 3), device=rot.device, dtype=torch.float32),
        "reye_pose": torch.zeros((1, 3), device=rot.device, dtype=torch.float32),
        "trans": (c2w_t[:3, :3] @ trans_cam + c2w_t[:3, 3]).unsqueeze(0),
    }
    return {key: value.cuda() for key, value in params.items()}


def select_human_gaussians(gaussians: GaussianOutput, idx: int) -> GaussianOutput:
    return GaussianOutput(
        xyz=gaussians.xyz[idx : idx + 1],
        scaling=gaussians.scaling[idx : idx + 1],
        rotation=gaussians.rotation[idx : idx + 1],
        opacity=gaussians.opacity[idx : idx + 1],
        shs=gaussians.shs[idx : idx + 1],
        use_rgb=gaussians.use_rgb,
    )


def interpolate(model, images, split, descriptors=None, match=None, concatenate=None):
    """Estimate target articulation, then render appearance from input views only."""
    sources, targets = split["input_frames"], split["target_frames"]
    indices = sorted(set(sources + targets))
    mesh = model.human_gs_head.smplx_mesh
    first = predict(model, [images[i] for i in indices])
    cameras = dict(zip(indices, get_model_c2ws(first)))
    ks, sizes = estimated_camera_inputs(first, 0.7)
    ks, sizes = dict(zip(indices, ks)), dict(zip(indices, sizes))
    params, people = {}, {}
    for i, pred in zip(indices, first["pred"]):
        count = pred["smpl_transl"].numel() // 3
        if match:
            people[i] = descriptors(pred, cameras[i])
        params[i] = [
            pred_smpl_params(pred, j, cameras[i]) for j in range(count if match else min(1, count))
        ]
        if not match and count and pred.get("smpl_expression") is not None:
            params[i][0]["expr"] = pred["smpl_expression"].reshape(-1, 10)[:1].cuda()
    del first, pred
    if not match:
        for i in indices:
            if not params[i]:
                params[i] = params[min((j for j in indices if params[j]), key=lambda j: abs(i - j))]
    second = predict(model, [images[i] for i in sources], [ks[i] for i in sources])
    poses = dict(zip(sources, get_model_c2ws(second)))
    bg = next(p["gaussians"] for p in reversed(second["pred"]) if p.get("gaussians") is not None)
    refs = {}
    for i, pred in zip(sources, second["pred"]):
        matches = {0: 0}
        if match:
            matches = match(*descriptors(pred, poses[i]), *people[i])
        refs[i] = {
            j: select_human_gaussians(pred["human_gaussians"], k) for j, k in matches.items()
        }
    for i in targets:
        src = select_source_frame(i, sources)
        alignment = anchor_rigid_transform(cameras[src], poses[src])
        matches = match(*people[src], *people[i]) if match else {0: 0}
        humans = []
        for target, source in matches.items():
            if source in refs[src]:
                humans.append(
                    make_human_from_params(
                        refs[src][source],
                        transform_smpl_params_rigid(params[i][target], *alignment),
                        mesh,
                        transform_smpl_params_rigid(params[src][source], *alignment),
                    )
                )
        human = concatenate(humans) if match and humans else next(iter(humans), None)
        c2w = transform_c2w_rigid(cameras[i], *alignment)
        rgb, _ = raster(bg, human, ks[i], c2w, sizes[i])
        yield images[i], rgb


def single_human(root, split, model, metrics):
    folder = root / split["scene"] / "images"
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return {
        "Full": [
            metrics.score(pred, target_rgb(path))
            for path, pred in interpolate(model, images, split)
        ]
    }
