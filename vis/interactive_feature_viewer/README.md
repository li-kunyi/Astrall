# OpenGaFF Interactive Feature Viewer

A cross-platform Tk desktop interface for inspecting an OpenGaFF Gaussian
checkpoint, visualizing its language features, and interactively highlighting
Gaussians matched by a text query.

The UI uses Python's cross-platform Tk toolkit. Rendering and model inference
use OpenGaFF's current `gsplat` CUDA renderer, so this version requires a
supported NVIDIA GPU and the OpenGaFF environment; macOS/CPU rendering is not
provided by the existing renderer.

## Launch

Run from the repository root. For per-scene models, supply the Gaussian, MLP
and Attention checkpoint directories:

```bash
python scripts/run_vis.py --mode per-scene \
  --gaussian_dir output/MT20261011-174736_30_000/l/ckpt30000 \
  --mlp_dir output/MT20261011-174736_30_000/l/ckpt30000 \
  --attn_dir output/MT20261011-174736_30_000/l/ckpt_attn10000 \
  --encoder clip
```

For feed-forward models, supply a Gaussian checkpoint and a separate tensor
containing one language feature per Gaussian, in the same order:

```bash
python scripts/run_vis.py --mode feed-forward \
  --gaussian_dir /path/to/gaussians \
  --language_feature_dir /path/to/features \
  --encoder siglip
```

Each directory option also accepts a file path. Gaussian directories must
contain `gaussians.pth` or `gaussian.pth`; feature directories must contain
exactly one of `lang_feat.pth`, `lang_feat.pt`, `gaussians_lang_feat.pth` or
`gaussians_lang_feat.pt`. The feature file must be a floating-point PyTorch
tensor of shape `(N, D)`, with `N` matching the Gaussian checkpoint. If a
directory contains multiple matching files, specify the desired file directly.

`--encoder` accepts `clip` or `siglip` (case-insensitive). The defaults are
CLIP for per-scene and SigLIP for feed-forward. CLIP uses ViT-B-16 with
OpenCLIP's `laion2b_s34b_b88k` weights; SigLIP uses
`google/siglip2-so400m-patch16-512` from
`ckpt/siglip2-so400m-patch16-512` by default. Use `--encoder-checkpoint` for a local
CLIP weights file or a SigLIP model ID/local directory. The encoder must match
the one that produced the language features; incompatible embedding dimensions
are rejected, but equal dimensions alone do not guarantee compatibility.

The app also supports direct launch and existing combined Chorus checkpoints:

```bash
python -m vis.interactive_feature_viewer.app --mode feed-forward \
  --gaussian-checkpoint output/scene/semantic/gaussians_siglip.pth \
  --encoder siglip
```

Direct launch also retains `--encoder fastclip` with `--encoder-checkpoint`
for MobileCLIP2-B. Per-scene model settings are read from `viewer_config.json`
alongside `attn_module.pth`; older checkpoints use defaults in
`arguments/__init__.py`. Only load trusted checkpoints.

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
- In per-scene mode the viewer caches Gaussian-to-slot attention weights rather
  than a full language vector per Gaussian. Text similarities are computed in
  slot space, including the reconstructed feature norm; PCA colors are also
  computed in an equivalent slot-derived space. PCA component signs may differ.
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
