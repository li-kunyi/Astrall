# `convert_real_to_colmap_depth.py` 使用说明

该脚本直接读取采集目录中的 LX 点云和图像/视频，按所选相机序列输出 COLMAP 文本模型、采样点云和深度图。不需要先生成校正 PLY。

## 输入

```text
MT20261009-105908/
├── image/
│   ├── cam_in_ex.txt
│   ├── img_pos.txt         # IMU pose per image/video frame
│   ├── video_cam0.mkv       # 视频示例
│   └── ...                  # 或 img0_*.jpg 图像序列
├── calib_online_final.yaml
└── MANIFOLD_*.lx
```

相机内参和畸变参数从 `image/cam_in_ex.txt` 读取；IMU 位姿从 `image/img_pos.txt` 读取；`Til` 和序列外参 `Tcl_i` 从采集目录根目录的 `calib_online_final.yaml` 读取。选择序列 0 时使用 `cam_0` 和 YAML 中的 `Tcl_0`；选择序列 1 时使用 `cam_1` 和 `Tcl_1`。

图像按帧号与 `img_pos.txt` 对齐，并同步选择对应的 LX 点云帧。相机到点云坐标系的位姿使用 `world_from_imu @ Til @ Tcl_i` 计算。LX 点的坐标保持为文件中已有的点云坐标，不再从 LX 帧头读取位姿或再次变换点。完成选帧后，每张图像的深度图和 RGB 投影都会使用全部已选点云帧生成。

## 运行

```powershell
conda activate test
cd C:\Users\zhaoshuang\Desktop\code\OpenGaFF

python .\convert_real_to_colmap_depth.py `
  --input "C:\Users\zhaoshuang\Desktop\data\MT20261009-105908" `
  --sequence 0 `
  --source auto `
  --frame-step 10 `
  --no-sample-lidar `
  --output "C:\Users\zhaoshuang\Desktop\data\MT20261009-105908_colmap"
```

默认优先使用选定序列的视频；没有视频时使用对应的图像序列。若要选择序列 1，设置 `--sequence 1`。`--frame-step` 默认 20，即每 20 帧选一帧。

## Tcl 外参

默认将 IMU 位姿通过 `Til` 和 `Tcl_i` 转换到相机位姿：

```text
world_from_camera = world_from_imu @ Til @ Tcl_i
```

点云不应用该外参变换；PLY 和 COLMAP 点坐标直接沿用 LX 中的点云坐标。使用 `--no-apply-tcl` 时相机位姿只应用 `Til`：

```powershell
--no-apply-tcl
```

LX 帧头位姿不用于相机姿态，仅用于按帧号/时间戳同步和读取对应的点云帧。

## 抽样和帧同步

`--point-stride` 默认值为 100。抽样在所选 LX 帧的有限点序列上连续进行，同一份抽样结果写入 COLMAP `points3D.txt` 和 `point_cloud.ply`。如需关闭抽样，使用 `--no-sample-lidar`。

当媒体帧数与 LX 帧数相同，默认按帧号同步；否则按时间戳选择最近的 LX 帧。可用 `--pose-index-offset` 调整帧号对应关系，或用 `--time-offset` 调整时间戳同步。

## RGB 和深度可视化

默认启用可视化（`--vis`）。`depth_vis/` 保存按距离着色的稀疏深度投影；
`rgb_vis/` 保存按 LX 点 RGB 颜色渲染的稀疏投影，重叠像素使用最近的点，
未投影到点的位置为黑色。关闭可视化使用 `--no-vis`；此时仍会生成原始
`depth/` 深度图。

## 输出

```text
<output>/
├── images/              # 抽取并去畸变后的图像
├── depth/               # 16 位深度 PNG，默认单位为毫米
├── depth_vis/           # 彩色深度预览 PNG
├── rgb_vis/             # 按激光点 RGB 颜色渲染的稀疏投影
├── point_cloud.ply      # 采样后的点云
└── sparse/0/
    ├── cameras.txt
    ├── images.txt
    └── points3D.txt     # 与 point_cloud.ply 相同的采样点
```

不再输出校正 PLY、原始全量 PLY 或 `conversion.json`。深度图和两类可视化均将全部选中 LX 帧的点投影到每张输出图像对应的相机视角；未投影到点的像素值为 0。

运行 `python .\convert_real_to_colmap_depth.py --help` 查看全部选项。
