# OpenGaFF Navigation Viewer

This viewer reuses the interactive feature viewer's model loading, text query,
render modes, and query bounding box. It adds 3D RRT* planning with visible
Gaussian centers treated as point obstacles. The selected bounding box defines
the object to face; the route ends at a collision-free approach point outside
the box, not at the object center.

Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python -m vis.navigation_viewer.app \
  --gaussian-checkpoint output/scene/l/ckpt30000/gaussians.pth \
  --attention-checkpoint output/scene/l/ckpt_attn10000
```

Replace the example checkpoint paths with the paths on your machine. The
remaining model and renderer options are the same as the interactive feature
viewer; see [its README](../interactive_feature_viewer/README.md).

## Navigation

1. Enter a start position in world X, Y, Z coordinates. The initial values are
   populated from the viewer camera position.
2. Set the stand-off distance from the object and obstacle clearance in world
   units. The planner searches around the selected bounding box for nearby
   points that satisfy clearance from visible Gaussian centers, preferring
   approach directions with an unobstructed view of the object.
3. Run **Search with Text** to select the destination. The target coordinate
   shown in the navigation section is the selected bounding-box center to face.
4. Choose **Plan 3D RRT***, then click **Navigation Start** to move the viewer's
   first-person camera along the route. The button changes to **Navigation Stop**
   while moving. The camera points toward the object
   center while following the route and when it reaches the approach point.

The planner uses the opacity-filtered 3DGS points as point obstacles and checks
the clearance along every route segment. This geometric approximation does not
provide a physical collision guarantee. If the start is within the configured
clearance of a Gaussian center, planning reports it as blocked; reduce the
clearance or adjust the start position. The destination is chosen from free
space around the box using the stand-off distance, and the camera faces the
box center. The first-person camera follows world-coordinate waypoints without
changing their height.
