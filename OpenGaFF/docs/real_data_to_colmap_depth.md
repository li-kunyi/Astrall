# Real LX data to COLMAP and depth

`convert_real_to_colmap_depth.py` reads the selected camera media and the
`MANIFOLD_*.lx` file directly. No intermediate corrected PLY is required.

## Inputs and calibration

The capture directory contains `image/cam_in_ex.txt`, `image/img_pos.txt`,
`calib_online_final.yaml`, camera media, and one `MANIFOLD_*.lx` file.
Intrinsics and distortion coefficients are read from `cam_in_ex.txt`; IMU poses
are read from `img_pos.txt`; `Til` and camera-to-lidar transforms are read from
`calib_online_final.yaml`. Sequence 0 uses `cam_0` and YAML `Tcl_0`; sequence
1 uses `cam_1` and YAML `Tcl_1`.

Each selected image is associated with its `img_pos.txt` pose and synchronized
to an LX frame in the same media-selection loop. Camera poses are expressed in
the point-cloud coordinate frame as
`world_from_camera = world_from_imu @ Til @ Tcl_i`. LX points are already in
the output point-cloud coordinates and are not transformed by the LX frame
header pose. After all selected frames are loaded, all selected points are
projected into every selected camera view for depth maps and visualizations.

## Tcl transform

The `Til` and selected `Tcl_i` transforms from `calib_online_final.yaml` are
applied to the IMU pose by default:

```text
world_from_camera = world_from_imu @ Til @ Tcl_i
```

`--no-apply-tcl` skips only `Tcl_i`; `Til` is still applied. The point-cloud
coordinates are not changed.

## Example

```powershell
python .\convert_real_to_colmap_depth.py `
  --input "C:\Users\zhaoshuang\Desktop\data\MT20261009-105908" `
  --sequence 0 `
  --source auto `
  --frame-step 20 `
  --point-stride 50 `
  --output "C:\Users\zhaoshuang\Desktop\data\MT20261009-105908_colmap"
```

Use `--sequence 1` for camera 1. The default frame interval is 20. Images are undistorted before export; each view's depth map uses all selected
LX point-cloud frames.

## RGB and depth visualizations

Visualizations are enabled by default with `--vis`. `depth_vis/` contains the
depth-colored sparse projection. `rgb_vis/` contains the sparse projection
colored with the LX point RGB values; when points overlap, the nearest point's
color is used and unprojected pixels remain black. Use `--no-vis` to skip both
visualizations while continuing to write the 16-bit depth maps in `depth/`.

## Outputs

```text
<output>/
├── images/
├── depth/
├── depth_vis/
├── rgb_vis/
├── point_cloud.ply
└── sparse/0/
    ├── cameras.txt
    ├── images.txt
    └── points3D.txt
```

`point_cloud.ply` and `points3D.txt` contain the same sampled points. Sampling
defaults to every 100th finite point among the selected LX frames; configure
the interval with `--point-stride`, or disable sampling with
`--no-sample-lidar`. The converter does not output the full-resolution PLY,
an intermediate corrected PLY, or a conversion metadata JSON file.
