# GALAv2

## Overview


## Installation Guide
### Clone Repository


### Environment Setup
```bash
conda create -n galav2 python=3.10
conda activate galav2
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
conda install -y -c "nvidia/label/cuda-12.1.0" cuda-toolkit
```

### Project Dependencies
```bash
pip install -r requirements.txt
micromamba install -c conda-forge gxx=11.4.0
```

### Submodules
```bash
# local install
pip install -e submodules/gsplat --no-build-isolation
pip install -e submodules/simple-knn --no-build-isolation

# install from github (recommend)
pip install git+https://github.com/nerfstudio-project/gsplat.git
pip install git+https://github.com/camenduru/simple-knn
```

## Preprocessing Requirements
### Install SAM for segmentation
```bash
# vanilla SAM
# pip install git+https://github.com/facebookresearch/segment-anything.git

# langsplat version
git clone https://github.com/minghanqin/segment-anything-langsplat.git
cd segment-anything
pip install -e .

# download checkpoints
cd ../../ckpts
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

### Huggingface for DINOv3 (optional)
```bash
pip install -U git+https://github.com/huggingface/transformers.git
```

### Install for DINOtxt (optional)
```bash
pip install -r requirements_dinotxt.txt
```

### Install CLIP (optional)
```bash
pip install open-clip-torch
```

### Install tiny cuda
```bash
python -m pip install setuptools==67.0.0
pip install --no-build-isolation "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
```

## Dataset Preparation
### Input Dataset
The dataset follows a structured format where each 3D scene is organized as follows:
```
lerf_ovs/
└── scene_name/           # Name of the specific scene (e.g., teatime)
    ├── distorted/        
    ├── images/           # Contains the original, unprocessed scene images
    ├── language_features/ # Pre-extracted language embeddings
    │   ├── frame_00001_f.npy
    │   └── frame_00001_s.npy
    │   ├── ...
    ├── sparse/0/      
    │   ├── test.txt     # Testing image list
    │   ├── cameras.bin 
    │   ├── images.bin
    │   └── points3D.bin 
    ├── stereo/         
```
Notes:
- Language features are pre-extracted and stored as 512-dimensional vectors
- For detailed information about feature levels and language feature extraction methodology, please refer to the [LangSplat repository](https://github.com/minghanqin/LangSplat). 

### Output Directory Structure
The pre-trained RGB model outputs are organized as follows:
```
output/
└── dataset_name/
    └── scene_name/
        ├── point_cloud/
        │   └── iteration_30000/
        │       └── point_cloud.ply      # Point cloud at 30K iterations
        ├── cameras.json                 
        ├── cfg_args                     
        ├── chkpnt30000.pth             # Model checkpoint at 30K iterations
        └── input.ply                    

```


## Usage
### End-to-end training pipeline

Run the pipeline from the project environment with a new or empty output
directory:

```bash
python scripts/train_pipeline.py \
  --dataset /path/to/dataset --output /path/to/new-output \
  --sam-checkpoint ckpt/sam_vit_h_4b8939.pth \
  --start-frame 0 --kf-every 10
```

It trains the three 3DGS stages, preprocesses the selected frames, trains the
instance and language stages consecutively, and launches the interactive viewer.
Use `--stream` for streaming preprocessing or `--no-viewer` on a headless
machine. `--help` lists stage iteration counts and repeated `--appearance-arg`
and `--semantic-arg` options for additional training parameters. Preprocessing
writes to the dataset's `preprocess` directory and reuses existing segmentation
files; semantic training uses only cameras with complete preprocessed features.
Frames without feature or segmentation files are skipped before their images
are loaded, including with `--load_all_images`; instance training also requires
compressed features, which are generated when missing.
PCA compression requires at least 16 extracted segments with the default
instance feature dimension.

The final 3DGS files are `appearance/l/ckpt<finetune-iterations>/gaussians.pth`
and `point_cloud.ply`. The per-scene viewer loads the instance checkpoint in
`semantic/l/ckpt<instance-iterations>` and the attention checkpoint in
`semantic/l/ckpt_attn<semantic-iterations>`. The instance checkpoint directory
also contains `lang_feat.pth`, a CPU float32 tensor of shape `(N, D)` in the same Gaussian
order as the instance checkpoint (`D` is the language feature dimension).
It is computed in batches with the same per-Gaussian inference as the viewer;
RGB and geometry inputs, when enabled, use the Gaussian's DC color and position.
The exported tensor requires approximately `N * D * 4` bytes of CPU memory and
disk space.
CLIP weights must be available to
the preprocessor and viewer.
Only load checkpoints from trusted sources; PyTorch checkpoint loading can
execute code.

For feed-forward semantics, use a separate Python environment compatible with
`thirdparty/Chorus` and its checkpoint:

```bash
python scripts/train_pipeline.py \
  --dataset /path/to/dataset --output /path/to/new-output \
  --mode feed-forward --chorus-python /path/to/chorus-env/bin/python \
  --chorus-checkpoint /path/to/chorus-checkpoint.pth
```

This branch skips SAM and per-scene semantic training. It runs Chorus
`run_block.py` with filtering disabled, then saves
`semantic/gaussians_siglip.pth`. The input is the final 3DGS PLY when available;
otherwise `gaussians.pth` is converted to a temporary PLY. The output follows
the `train_abs.py` checkpoint layout `(model_params, iteration)` with a
17th model parameter containing the `(N, 1152)` SigLIP2 features in Gaussian
order. PLY inputs do not contain training state or an iteration; those fields
are `None`, and the SH degree is inferred from the PLY. Missing or filtered
features cause an error rather than a partial checkpoint.

The viewer and SigLIP preprocessor load `google/siglip2-so400m-patch16-512`
from `ckpt/siglip2-so400m-patch16-512` by default. Keep the model weights,
tokenizer, configuration and image processor files in that directory. The viewer
also accepts another local directory or model ID via `--encoder-checkpoint`.
Run
`python scripts/feed_forward.py --help` to apply Chorus to an existing PLY,
PTH, or checkpoint directory. Chorus inference and SigLIP viewing require
their respective model weights and compatible environments.

To visualize existing models, use `scripts/run_vis.py`:

```bash
python scripts/run_vis.py --mode per-scene \
  --gaussian_dir /path/to/ckpt --mlp_dir /path/to/ckpt \
  --attn_dir /path/to/ckpt_attn --encoder clip

python scripts/run_vis.py --mode feed-forward \
  --gaussian_dir /path/to/gaussians --language_feature_dir /path/to/features \
  --encoder siglip
```

The encoder must match the saved language feature space. See the
[viewer documentation](vis/interactive_feature_viewer/README.md) for accepted
file names, feature shapes and local encoder weights.

### Multi-resolution training

`train_multi_res.py` uses `arguments/args_multi_res.py` and trains a single
view per iteration at downsampling factors 8, 4, 2 and 1, in that order:

```bash
python train_multi_res.py -s <dataset> -m <output> --iterations 10000
```

Each resolution runs `--iterations` steps. The Gaussian, light-refinement and
depth-calibration parameters and optimizer states carry over; iteration counts,
learning-rate schedules and densification statistics restart at each resolution.
Densification is disabled at 1/8 resolution. At 1/4, 1/2 and full resolution,
it follows `--densify`, `--densify_from_iter` and `--densify_until_iter`.
Checkpoints, including the final checkpoint of each resolution,
are stored under `<output>/resolution_<factor>/ckpt<iteration>/`. Use
`--ckpt_path <checkpoint-directory>` to resume within a resolution and then
continue through the remaining resolutions.

### Three-stage viewpoint-block training

`train_abs.py` and `train_multi_res.py` denoise ground-truth images for the
L1 and SSIM appearance losses by default using two passes of a 49x49 bilateral filter for
continuous high-ISO noise (spatial sigma 12 pixels, RGB range sigma 0.15
for images in [0, 1]). It is not designed to remove isolated impulse noise.
Denoising uses the full image regardless of the loss mask, and the denoised
image is also used for training visualization. The larger filter is computationally
expensive and may strongly smooth texture and low-contrast edges, or leave strong noise; it cannot guarantee preservation
of isolated one-pixel details. Pass
`--denoise_gt_image False` to disable it. `train_block.py` uses a separate
appearance loss and does not support this option.

For `train_abs.py`, `--stage1_resolution`, `--stage2_resolution` and
`--stage3_resolution` configure the training image resolution independently.
Each uses the same convention as `--resolution`: 1, 2, 4 and 8 are downsampling
factors, -1 selects automatic sizing, and other positive values specify image
width. The default 0 inherits `--resolution`. Depth calibration is shared across
the different-resolution copies of each training camera.

`train_block.py` uses the independent defaults in `arguments/args_block.py`:

```bash
python train_block.py -s <dataset> -m <output> --downsample_factor 1 \
  --num_blocks 16 --block_iterations 30000
```

For outdoor scenes, `train_abs.py` and `train_block.py` accept
`--sky_mask True` (default `True`; use `--sky_mask False` to disable). On fresh initialization this adds a
trainable Gaussian hemisphere around the input points and all scene cameras.
Its upward direction is inferred from camera orientations, and its spacing and
Gaussian scales adapt to the scene and initial point scales. The cameras must
have a consistent upward orientation; otherwise initialization reports an
error. This is a geometric sky initialization, not an image segmentation mask.
Loading a saved PLY or training checkpoint uses its existing Gaussians rather
than adding another dome. Sky Gaussians remain subject to the existing
densification and opacity/size pruning rules during training.
All training outputs retain sky Gaussians. The boundary is saved as
`sky_bounds.json` with stage 1 and final checkpoints and restored on resume.
To export a separate model without sky after training, run:

```bash
python scripts/remove_sky.py --input <output>/l/ckpt<iteration> \
  --output <new-output-directory>
```

The script writes a filtered `gaussians.pth`, `point_cloud.ply`, boundary and
available model sidecars without changing the input. It filters per-Gaussian
checkpoint attributes and optimizer state together; separately saved language
features are not filtered and must not be used with the exported model unless
they are realigned. Use `--bounds /path/to/sky_bounds.json` to select a boundary
from another checkpoint. Removal uses a fixed sphere centered on the initialized
dome, with radius midway between the initial scene/camera bounding radius and
the dome radius. Scene points that move outside are also removed, while sky
points that move inside remain.

For older checkpoints without this file, enabling sky masking recomputes the
boundary when resuming training and emits a warning; the original input points
and camera poses must therefore be unchanged. The export script requires an
existing boundary file and only trusted PyTorch checkpoints should be used.

Training images must be named `<viewpoint>_cam0`, `<viewpoint>_cam1`, or
`<viewpoint>_cam2` (plus an image extension). Available training cameras with
the same prefix stay together. The sorted viewpoint groups are divided into
`--num_blocks` non-empty, approximately equal groups; there must be at least
that many training viewpoints. Test cameras are not used in block training.
`--block_overlap m` (default 0) adds the last `m` viewpoint groups of each
block to the next block. A viewpoint group includes all cameras with the same
prefix; `m` must not exceed the size of any preceding block.

1. Stage 1 trains all training views for `--iterations` steps (default 30000)
   using image L1 and SSIM losses only, without densification, pruning, or
   opacity reset.
2. During stage 2, the global Gaussian model is kept in CPU memory. Before
   each block, its views are rendered against GPU batches of the stage 1
   model to select the union of their visible Gaussians. The batch size is
   limited by `--visibility_batch_size` (default 100000). Only the selected
   subset is transferred to the GPU for training, including densification
   and pruning, using image and enabled depth/normal/scaling losses. The
   result is saved to disk and released without modifying the stage 1 model.
   Each block gets a fresh Gaussian optimizer and learning-rate schedule
   with the same hyperparameters. When light refinement is enabled, its
   network and optimizer are shared across blocks. `--block_iterations 0` uses
   the stage 1 iteration count; the default is 30000 steps per block.
3. Stage 3 reads all saved blocks and concatenates their Gaussians on the CPU,
   then moves the merged model to the GPU and initializes
   fresh optimizers. It trains all views for `--finetune_iterations` steps
   (default 10000) with densification disabled and instance-feature training
   enabled from the first step. Depth/normal/scaling losses remain enabled as
   configured. Gaussians visible in multiple blocks appear once per block;
   Gaussians invisible to every block are not included.

In `train_abs.py`, both `--block_strategy` options assign cameras using
non-overlapping top-view regions with approximately balanced camera counts.
The default `opacity` starts every block with a copy of all Gaussians at opacity
0.01. Stage 3 concatenates all saved blocks and sets every opacity to 0.01.
The `divide` option starts each block with its region's Gaussians plus the
depth-filtered visible Gaussians, then retains only trained centers inside each
block's region during stage 3 merging. `--block_overlap` must be 0, and
`--merge_voxel_size` does not affect either merge. Changing strategies requires
retraining stage 2 blocks in a new output directory.

Pass `--gt_depth` to enable the existing GT-depth supervision (and provide the
corresponding `depths/` PNGs); it is disabled by default. Stage 3 requires the
existing instance masks and, when `--use_preprocessed_feature True`, extracted
features. Normal losses require a gsplat build supporting normal rendering.
Use `--densify False` to disable densification and opacity reset in stage 2.

`train_abs.py` enables per-camera 64D light embeddings and a shared residual
CNN by default; pass `--use_light_refinement False` to disable them. The
CNN-refined image is used for the L1 loss, while SSIM remains computed from the
raw rendered image. The light-refinement rates are configurable in
`arguments/args_block.py` and decay over each stage's training iterations:
Stage 1 uses `0.005` → `0.0005`, each Stage 2 block restarts at `0.0005` →
`0.00005`, and Stage 3 uses `0.00005` → `0.0000005`. The shared network and
optimizer state are saved with stage 1 and completed stage 2 checkpoints; the
final network and camera embeddings are saved as `light_refinement.pth`.
`train_block.py` does not support light refinement; pass
`--use_light_refinement False` when using that script.

`train_abs.py` samples and renders one training image per iteration. The legacy
`--num_render_views` option must be 1; multi-view training is no longer supported.

`train_abs.py` adds a two-level Haar detail loss in stages 2 and 3, comparing
the raw rendered image with the original GT image inside the image margin.
Only medium- and high-frequency coefficients are used, weighted 2:1. The
optional image mask excludes any coefficient whose full support includes a
masked or padded pixel; if no 2x2 support is valid, the loss is zero.
GT detail coefficients are soft-thresholded using noise estimated from the
finest diagonal band, and coefficients below the threshold do not contribute.
This reduces approximately independent noise, but cannot reliably distinguish
correlated noise or very fine texture. If GT contains exposure differences,
raw-render detail supervision may also be affected.

The multiplier increases linearly from zero at iteration 0 to
`--lambda_wavelet_detail` (default 0.05) at the final iteration, restarting
for every stage 2 block and for stage 3; set it to 0 to disable the loss.
`--wavelet_noise_multiplier` (default 3.0) controls the estimated-noise
threshold, and `--wavelet_noise_floor` (default 0.01 in Haar coefficient
units for images in [0, 1]) sets its minimum. TensorBoard records `appearance/train/wavelet_detail_loss`
and `appearance/train/wavelet_detail_weight`. These options are specific to
`train_abs.py`; changing them requires retraining stage 2 blocks.

Stage 1 checkpoints are written to `<output>/ckpt<iteration>/` and can be
resumed with `--ckpt_path <output>/ckpt<iteration>`; only stage 1 checkpoints
without instance features are accepted. Completed stage 2 blocks are saved
atomically under `<output>/stage2_blocks/block_0001.pth`, etc. Restart the
same command with the same output directory and settings to load the final
stage 1 checkpoint automatically and skip completed blocks.
Stage 2 estimates gravity from camera orientations, falling back to planar
Gaussian or camera distributions, and records the spatial region with each
block checkpoint. For `divide`, per-camera expansion uses projected radii and a rendered-depth
check; occlusion is approximate at each Gaussian center. Its depth threshold
is the rendered depth plus two Gaussian depth standard deviations, 0.0001,
and `--visibility_depth_tolerance` times the rendered depth (default 0.1).
Larger values retain more distant Gaussians; 0 restores the previous threshold.
Changing this setting requires retraining `divide` stage 2 blocks.
Camera pose optimization follows the `slam` schedule: stage 1 after iteration
2000 and all of stage 2. `--cam_rotation_lr` and `--cam_translation_lr` both
default to 0.0005. Camera pose and optimizer state are saved in checkpoints.
Each block also has a viewer-compatible Gaussian PLY next to its checkpoint,
such as `<output>/stage2_blocks/block_0001.ply`. Missing block PLY files are
regenerated from completed checkpoints when training resumes.
Changing the stage 1 checkpoint, cameras, or run settings requires a new output directory
or removal of the old `stage2_blocks/` directory. Completed blocks must form
a prefix because pose and optimizer state are shared. An interrupted block is
trained again from its beginning;
stage 3 itself is not resumed. The final model and instance features are saved under
`<output>/<level>/ckpt<finetune_iterations>/`, while the final PLY is under
`point_cloud/iteration_<total_steps>/`, where total steps include every block.
TensorBoard steps are cumulative across stages, including skipped blocks.
When `--verbose True`, stage 2 visualizations are saved separately under
`<output>/log_images/block_1/`, `<output>/log_images/block_2/`, and so on.
Stage 1 and stage 3 visualizations remain in `<output>/log_images/rgb/`.

`train_abs.py` uses gsplat's `DefaultStrategy` for stage 2 densification,
pruning and opacity resets. Pass `--abs_grad True` to enable absolute
screen-space gradients in both the strategy and the color rasterizer; it
defaults to `False`. For absolute gradients, gsplat recommends a higher
`--densify_grad_threshold`, for example `0.0008` instead of `0.0002`.
The existing densification start, stop, interval, opacity reset interval,
and `--percent_dense` options configure the strategy. Its pruning and
opacity-reset behavior follows gsplat, not the legacy `train_block.py` code:
the opacity pruning threshold remains 0.05, and resets cap opacity at 0.1.
With `--block_strategy opacity`, stage 3 also runs this strategy when
`--densify True`, strictly after `--finetune_densify_from_iter` (default 500)
and before `--finetune_densify_until_iter` (default 15000). Refinement occurs
at `--densification_interval` multiples, and the previous halfway opacity
pruning is disabled for this strategy. Select a start late enough for useful
Gaussians to rise above 0.05; otherwise pruning may remove all Gaussians.
The same risk applies in stage 2: configure `--densify_from_iter` accordingly.
The `divide` strategy preserves the previous stage 3 pruning behavior.
The two scripts' stage 2 block checkpoints cannot be mixed; use separate
output directories. `--densify False` disables the strategy.

### Training metrics

Training logs losses to TensorBoard every 100 iterations and evaluates
train/test PSNR every `--test_every` iterations (default: 1000). Logs are stored
in separate `<model_path>/tensorboard/YYYY-MM-DD-HHMM-<unique>` run directories
(local time) and can be viewed with:

```bash
tensorboard --logdir <model_path>/tensorboard
```

The TensorBoard Text tab contains the run start time, parsed command-line
arguments, and effective model, optimization, and pipeline parameters, including
training-time overrides. The unique suffix distinguishes runs started in the
same minute.

Appearance training computes image and normal losses on a random half-height,
half-width crop of the current view by default. Pass `--appearance_full_image`
to compute them on the full image instead. The image margin still excludes the
outer border for L1, SSIM, and normal losses; FFT uses the whole selected
region. Gaussian scaling regularization uses all visible Gaussians.
Instance-feature training and PSNR evaluation use the full view.
Appearance training logs losses from the current training view as
`appearance/train/*` and separately logs mean PSNR over available training and
test views as `appearance/train/psnr` and `appearance/test/psnr`. Missing image
files are skipped, while other loading errors are reported. Test PSNR requires
test cameras (`--eval True`). The `appearance/gaussian_count` scalar records
the number of Gaussians after each densification and pruning step. Inactive
loss components are omitted. `ins_loss` is the
unweighted feature-matching loss when preprocessed features are enabled, or the
unweighted contrastive clustering loss otherwise; `cons_loss` is logged
separately when applicable. `loss` includes the weighted active components.
Semantic training logs the current sampled batch as `semantic/*`. Each scalar
uses the corresponding stage's iteration as its step.

### Prerequisites
#### Preprocessing with SAM and feature extractor
```bash
# Train gaussian model
python preprocessor/run.py --dataset_path /home/kunyi/work/data/lerf_ovs/figurines --sam_ckpt_path ckpt/sam_vit_h_4b8939.pth --encoder dinov3 --empty_bg
```

FastSAM can be selected instead; provide its checkpoint if it is not at the default path:
```bash
python preprocessor/run.py --dataset_path /path/to/dataset --segmentation_method fastsam --fastsam_ckpt_path thirdparty/FastSAM/weights/FastSAM.pt --encoder dinov3 --empty_bg
```

To segment and encode each image before moving on to the next one, use the streaming entry point with the same options:
```bash
python preprocessor/run_stream.py --dataset_path /path/to/dataset --segmentation_method fastsam --sam_ckpt_path thirdparty/FastSAM/weights/FastSAM.pt --encoder dinov3 --empty_bg
```

Both entry points also accept `--encoder siglip` to encode SAM segments with
`google/siglip2-so400m-patch16-512`. The 1152-dimensional embeddings and
segmentation maps are saved under `preprocess/features/l/siglip/`. This
requires the Transformers dependency and the model weights; the existing
per-scene semantic trainer currently expects 512-dimensional CLIP features.

Both entry points accept `--start-frame` and `--end-frame` as zero-based,
inclusive indices into the sorted image list (defaults: first and last frame).
Use `--kf-every K` to process every Kth frame starting at `--start-frame`;
K must be positive and defaults to 1. For example, `--start-frame 1
--end-frame 6 --kf-every 2` selects frames 1, 3, and 5.

For a selected frame range, existing `preprocess/SAM/<frame>.npy` results are
reused instead of rerunning SAM or FastSAM. Feature extraction still runs for
all selected frames. Existing results are checked by file existence only, not
against the segmentation method or settings; delete them to force segmentation
again after changing those settings.


#### 1. Train and Render RGB Gaussian Model
```bash
# Train gaussian model
python train.py -s $DATA_SOURCE_PATH -m $MODEL_OUTPUT_PATH --iterations 30000
```

Training loads all camera images onto the configured data device by default.
For datasets with many images, pass `--load_all_images False` to load only the
selected camera's image and depth map during each training iteration.
In this mode, training skips COLMAP views whose image files are missing, with
a warning. Training stops with an error if no training images remain; missing
depth maps or other image-loading errors are still reported as errors.

Image masks are disabled by default. Pass `--image_mask` to load masks from
`masks` using the image's relative path with a `.png` extension, and apply them
to appearance and semantic training. When enabled, missing or empty masks
cause an error.

Monocular depth supervision is optional. Pass `--gt_depth` to load 16-bit PNG
depth maps from `depths/`, using the image's relative path and `.png` extension.
Values are interpreted as millimeters and converted to meters; zero pixels are
invalid, and maps are resized to the training image using nearest-neighbor
sampling. This is separate from the existing `--depths` inverse-depth input.
Each training camera learns its own positive depth scale and depth shift
(initially 1 and 0). The corrected depth is compared with rendered depth, and
its world-space normals are compared with rendered normals. Invalid pixels and
optional image masks are excluded; normal supervision also requires valid
neighboring depths. Both losses use the image margin.

Use `--lambda_gt_depth` and `--lambda_gt_depth_normal` to set their weights
(both default to 0.05), and `--gt_depth_lr` to set the calibration learning
rate (default 0.001). Set the normal weight to 0 if the installed gsplat cannot
render normals. Missing or invalid depth files and empty supervision masks are
errors. Calibration parameters and optimizer state are saved alongside the
Gaussian checkpoint in `gt_depth_calibration.pth`. When resuming an older
checkpoint without that file, calibration starts from its initial values with
a warning.

In `train_abs.py`, GT-depth losses are also used in stage 1 after iteration
2000; both configured loss weights are scaled to one tenth during that stage.
The stage 1 calibration learning rate remains `gt_depth_lr`, while stages 2
and 3 use one tenth of it.
