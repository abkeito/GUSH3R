# GUSH3R 🍬

## Environment Setup

Create a conda environment. Python 3.10 is recommended.

```bash
conda create -n gush3r python=3.10 -y
conda activate gush3r
```

Install PyTorch for your CUDA version. On machines with CUDA 12.x, use the CUDA 12.1 wheels:

```bash
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
```

If you previously created the environment with the wrong CUDA wheel, recreate it:

```bash
conda deactivate
conda env remove -n gush3r
conda create -n gush3r python=3.10 -y
conda activate gush3r
```

Install Python dependencies. `requirements.txt` includes PyTorch/CUDA-matched packages such as `torch_scatter` and `gsplat`, and assumes PyTorch 2.2.0 + CUDA 12.1 has already been installed:

```bash
pip install -r requirements.txt
```

Install PyTorch3D and the Gaussian rasterizer:

```bash
pip install --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git@2d4d345b6fd2720580bff5f63dcbd3b230b43996
pip install --no-build-isolation git+https://github.com/ashawkey/diff-gaussian-rasterization.git
```

`--no-build-isolation` is needed because these setup scripts import the already-installed PyTorch package while compiling CUDA extensions.

If OpenCV causes GUI-related issues on a headless machine, use:

```bash
pip uninstall opencv-python -y
pip install opencv-python-headless
```

## Required Weights and Assets

GUSH3R needs one merged inference checkpoint and SMPL/SMPL-X related body model files.

### 1. GUSH3R Checkpoint

Place the merged checkpoint here:

```text
checkpoints/gush3r.pth
```

For example, if the checkpoint is hosted on Hugging Face:

```bash
mkdir -p checkpoints
huggingface-cli download <YOUR_ORG_OR_USER>/GUSH3R gush3r.pth --local-dir checkpoints
```

The `gush3r.pth` checkpoint should contain:

- merged background + human model weights
- model construction arguments
- the HumanGS SMPL-X sampling cache

### 2. Body Model Files

SMPL and SMPL-X model files require accepting their official licenses, so they are not included in this repository. You can use the helper script below after registering on the official sites:

- SMPL: https://smpl.is.tue.mpg.de/
- SMPL-X: https://smpl-x.is.tue.mpg.de/

```bash
pip install gdown
bash scripts/fetch_body_models.sh
```

The script downloads MultiHMR, prompts for SMPL/SMPL-X credentials, and places files under `src/models/`.

Expected layout:

```text
src/models/
  body_models/
    J_regressor_h36m.npy
    smpl_mean_params.npz
    smplx2smpl.pkl
    smplx2smpl_joints.npy
  multiHMR/
    multiHMR_896_L.pt
  smpl/
    SMPL_FEMALE.pkl
    SMPL_MALE.pkl
    SMPL_NEUTRAL.pkl
    J_regressor_h36m.npy
  smplx/
    SMPLX_FEMALE.npz
    SMPLX_MALE.npz
    SMPLX_NEUTRAL.npz
    ...
```

If the script fails because one of the official download URLs changes, download the files manually from the official websites and copy them into the same layout.

## Run Inference

Put an input video at `examples/demo.mp4`, then run:

```bash
python infer.py \
  --seq_path examples/demo.mp4 \
  --output_dir outputs/demo
```

For a quick smoke test:

```bash
python infer.py \
  --seq_path examples/demo.mp4 \
  --output_dir outputs/demo \
  --max_frames 3
```

The output video is saved to:

```text
outputs/demo/render.mp4
```

Intermediate rendered frames are saved to:

```text
outputs/demo/merged_render/
```

## Useful Inference Options

```bash
python infer.py \
  --seq_path examples/demo.mp4 \
  --output_dir outputs/demo \
  --bg_gaussian_max 2000000 \
  --bg_mask_threshold 0.02 \
  --bg_voxel_size 0.005 \
  --subsample 1
```

Common options:

- `--max_frames`: limit the number of frames for quick tests
- `--subsample`: use every Nth frame
- `--bg_gaussian_max`: maximum number of accumulated background Gaussians
- `--bg_mask_threshold`: human-mask threshold used when filtering background Gaussians
- `--bg_voxel_size`: voxel size for background Gaussian merging
- `--use_ttt3r`: enable TTT3R recurrent update
