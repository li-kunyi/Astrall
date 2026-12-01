# OpenGaFF Interactive Feature Viewer

A cross-platform Tk desktop interface for inspecting an OpenGaFF Gaussian
checkpoint, visualizing its language features, and interactively highlighting
Gaussians matched by a text query.

The UI uses Python's cross-platform Tk toolkit. Rendering and model inference
use OpenGaFF's current `gsplat` CUDA renderer, so this version requires a
supported NVIDIA GPU and the OpenGaFF environment; macOS/CPU rendering is not
provided by the existing renderer.

## Launch

Run from the repository root. Supply the Gaussian checkpoint, Attention
checkpoint directory. By default, text queries use CLIP ViT-B-16 with
OpenCLIP's `laion2b_s34b_b88k` pretrained weights:

```bash
CUDA_VISIBLE_DEVICES=0 \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python -m vis.interactive_feature_viewer.app \
  --gaussian-checkpoint output/MT20261011-174736_loop_people_clean_COLMAP/l/ckpt30000/gaussians.pth \
  --attention-checkpoint output/MT20261011-174736_loop_people_clean_COLMAP/l/ckpt_attn10000
```

To use MobileCLIP2-B instead, append these options to the launch command:

```bash
  --encoder fastclip \
  --encoder-checkpoint /path/to/mobileclip2_b.pt
```

Replace example checkpoint paths with the paths on your machine.

By default the app looks for `mlp.pth` beside `gaussians.pth` and uses a white
background. For new checkpoints, model settings are read from
`viewer_config.json` alongside `attn_module.pth`; older checkpoints use the
defaults in `arguments/__init__.py`. The SH degree and slot count are read from
the checkpoints. Use `--mlp-checkpoint` to provide another MLP directory.

For a Chorus feed-forward checkpoint containing Gaussian parameters and SigLIP2
features, use:

```bash
python -m vis.interactive_feature_viewer.app --mode feed-forward \
  --gaussian-checkpoint output/scene/semantic/gaussians_siglip.pth
```

Feed-forward queries use `google/siglip2-so400m-patch16-512`. Supply
`--siglip-model /path/to/local/model` to use a local copy of those weights.
Per-scene mode uses CLIP or MobileCLIP. Only load trusted checkpoints.

## Controls

- **View mode** and **Reset view** are at the top of the right-hand sidebar.
- The heading reads **Open Vocabulary 3D Gaussian VIewer**. The interface uses
  Helvetica or Arial typography, a light panel layout, and a teal primary action.
- Enter a text query in the search bar centered near the bottom of the Gaussian
  viewer and click **Search with Text** (or press Enter).
- Left-drag: orbit the camera; dragging vertically now follows the drag direction.
- Double-click a Gaussian in the viewer to set it as the new orbit center.
- Right- or middle-drag: pan.
- Mouse wheel: zoom (wheel up moves away; wheel down moves closer; also works
  with Linux wheel events).
- Render mode: switch between RGB, PCA-colored language features, depth,
  normals, and query relevance. Normal mode uses gsplat-rendered normals when
  supported by the installed version, and otherwise derives normals from depth.
- Similarity is computed between the selected encoder's text embedding and each Gaussian's language
  feature (Attention in per-scene mode, Chorus in feed-forward mode). Selected Gaussians are shown by blending their original RGB
  colors with red; unselected Gaussians retain their original colors at 70%
  brightness.
- Adjust **Match threshold** to change the selection. **Show selected Gaussians only**
  hides the unselected points in query mode and displays the selected Gaussians
  with their original RGB colors instead of the query heatmap. Enabling it also
  moves the orbit center according to **Selected-only coordinate origin**:
  **Local (box center)** uses the current bounding-box center, while
  **Global (0, 0, 0)** uses the world origin. The selector is available when
  selected-only mode is enabled.
- Adjust **Bounding-box point range** to choose what fraction (50–100%) of
  selected points, ranked by distance from their median center, defines the box.
  The sidebar reports the box and its center in world coordinates, plus the
  number of excluded points.
- **Show bounding boxes** overlays the bounding box in the 3D view; it
  follows camera orbit and zoom. A marker indicates the box center, and the box
  is drawn in muted green.
- **Clear query / restore RGB** resets the selection and display.
