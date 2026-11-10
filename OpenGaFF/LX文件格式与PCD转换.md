# .lx 逐帧点云格式与 PCD 转换

本文说明当前数据集中的 <code>.lx</code> 文件结构，并给出将整个文件合并为一个二进制 <code>XYZRGB</code> PCD 的完整 Python 程序。

## 1. 文件总体结构

<code>.lx</code> 是逐帧点云容器，不是单个全局点云：

~~~text
帧 0 头部（52 字节）
帧 0 点数据（point_count × 16 字节）
帧 1 头部（52 字节）
帧 1 点数据（point_count × 16 字节）
...
帧 N 头部（52 字节）
帧 N 点数据（point_count × 16 字节）
文件尾（4 字节）
~~~

文件大小应满足：

~~~text
文件大小 = Σ(52 + point_count × 16) + 4
~~~

所有多字节数值均为小端序。

## 2. 每帧头部

头部固定为 52 字节，对应 Python <code>struct</code> 格式：

~~~python
<I3f4fIdII
~~~

| 偏移 | 类型 | 字段 | 说明 |
|---:|---|---|---|
| 0 | uint32 | unknown0 | 保留字段 |
| 4 | float32 | tx | 位姿平移 X |
| 8 | float32 | ty | 位姿平移 Y |
| 12 | float32 | tz | 位姿平移 Z |
| 16 | float32 | qx | 四元数 X |
| 20 | float32 | qy | 四元数 Y |
| 24 | float32 | qz | 四元数 Z |
| 28 | float32 | qw | 四元数 W |
| 32 | uint32 | frame_index | 帧编号 |
| 36 | float64 | timestamp | 时间戳 |
| 44 | uint32 | unknown44 | 保留字段 |
| 48 | uint32 | point_count | 本帧点数 |

尺寸核算：

~~~text
4 + 12 + 16 + 4 + 8 + 4 + 4 = 52 字节
~~~

四元数顺序必须按 <code>qx, qy, qz, qw</code> 读取，不能按 <code>qw, qx, qy, qz</code> 读取。

## 3. 每个点

每个点固定为 16 字节：

~~~text
float32 x
float32 y
float32 z
uint8   r
uint8   g
uint8   b
uint8   a
~~~

对应：

~~~python
<3f4B
~~~

其中：

- XYZ 是当前帧的 LiDAR 局部坐标。
- RGBA 是点颜色。
- 输出 XYZRGB PCD 时只取 RGB，忽略 A。
- 不能直接把输入的 RGBA 四字节当作 PCD packed RGB；应显式计算 <code>(r &lt;&lt; 16) | (g &lt;&lt; 8) | b</code>。

## 4. 局部坐标转全局坐标

当头部位姿表示 LiDAR 局部坐标到全局坐标的变换时：

~~~text
p_global = R(q) · p_local + t
t = [tx, ty, tz]ᵀ
q = [qx, qy, qz, qw]
~~~

四元数应先单位化。对 <code>q=(x,y,z,w)</code>，旋转矩阵为：

~~~text
[1-2(y²+z²)   2(xy-zw)     2(xz+yw)]
[2(xy+zw)     1-2(x²+z²)   2(yz-xw)]
[2(xz-yw)     2(yz+xw)     1-2(x²+y²)]
~~~

NumPy 使用行向量批处理时，对应写法是：

~~~python
xyz_global = xyz_local @ R.T + translation
~~~

如果只想保留逐帧局部点坐标，不应应用位姿。下面程序可通过 <code>--coordinates local</code> 切换。

专用校正脚本严格使用 LX 文件每帧头部的位姿，按上述
<code>local-to-global</code> 公式将该帧的 LiDAR 局部 XYZ 转成全局坐标；
不读取外部位姿文件，也不反向解释帧头变换。该脚本写入的 PLY 标记为
<code>lx_pose_direction local-to-global</code>，下游转换器据此使用相同的
LX 位姿方向。若要使用其他方向，应先明确修改本转换约定，而不是混用外部位姿。

## 5. PCD 输出约定

程序输出合并后的二进制 PCD：

~~~text
FIELDS x y z rgb
SIZE   4 4 4 4
TYPE   F F F F
COUNT  1 1 1 1
DATA binary
~~~

每个输出点仍为 16 字节：

- X、Y、Z：三个 little-endian float32。
- RGB：将 <code>0x00RRGGBB</code> 的 uint32 位模式重新解释为 float32。这是 PCL/PCD 常用的 packed RGB 表示。
- 标准 XYZRGB PCD 不保存逐帧时间戳、frame_index 和 alpha。

## 6. 完整转换代码

依赖：

~~~powershell
pip install numpy
~~~

将下面代码保存为 <code>lx_to_pcd.py</code>。

~~~python
#!/usr/bin/env python3
import argparse
import math
import os
import shutil
import struct
from pathlib import Path

import numpy as np


HEADER = struct.Struct("<I3f4fIdII")
HEADER_SIZE = 52
POINT_SIZE = 16
assert HEADER.size == HEADER_SIZE

POINT_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
], align=False)

PCD_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4"),
], align=False)

assert POINT_DTYPE.itemsize == 16
assert PCD_DTYPE.itemsize == 16


def decode_header(raw: bytes) -> dict:
    if len(raw) != HEADER_SIZE:
        raise ValueError(f"帧头不足 {HEADER_SIZE} 字节")

    values = HEADER.unpack(raw)
    names = (
        "unknown0", "tx", "ty", "tz",
        "qx", "qy", "qz", "qw",
        "frame_index", "timestamp", "unknown44", "point_count",
    )
    return dict(zip(names, values))


def scan_lx(lx_path: Path) -> dict:
    """第一遍扫描：校验结构并统计帧数、总点数和时间范围。"""
    file_size = lx_path.stat().st_size
    if file_size < 4:
        raise ValueError("文件不足 4 字节，缺少文件尾")

    data_end = file_size - 4
    frame_count = 0
    total_points = 0
    first_timestamp = None
    last_timestamp = None
    previous_timestamp = None
    previous_frame_index = None

    with lx_path.open("rb") as f:
        while f.tell() < data_end:
            frame_start = f.tell()
            remaining = data_end - frame_start
            if remaining < HEADER_SIZE:
                raise ValueError(
                    f"偏移 {frame_start} 处只剩 {remaining} 字节，"
                    "不足一个完整帧头"
                )

            header = decode_header(f.read(HEADER_SIZE))
            point_count = int(header["point_count"])
            payload_bytes = point_count * POINT_SIZE
            payload_end = f.tell() + payload_bytes

            if payload_end > data_end:
                raise ValueError(
                    f"帧 {header['frame_index']} 的点数据越界："
                    f"需要到 {payload_end}，数据区结束于 {data_end}"
                )

            timestamp = float(header["timestamp"])
            if not math.isfinite(timestamp):
                raise ValueError(
                    f"帧 {header['frame_index']} 的 timestamp 不是有限数"
                )
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError(
                    f"timestamp 非单调：{previous_timestamp} -> {timestamp}"
                )
            if (
                previous_frame_index is not None
                and header["frame_index"] <= previous_frame_index
            ):
                raise ValueError(
                    "frame_index 非递增："
                    f"{previous_frame_index} -> {header['frame_index']}"
                )

            if first_timestamp is None:
                first_timestamp = timestamp
            last_timestamp = timestamp
            previous_timestamp = timestamp
            previous_frame_index = header["frame_index"]
            total_points += point_count
            frame_count += 1
            f.seek(payload_bytes, os.SEEK_CUR)

        if f.tell() != data_end:
            raise ValueError(
                f"帧数据没有恰好结束于文件尾之前：{f.tell()} != {data_end}"
            )

        footer = f.read(4)
        if len(footer) != 4 or f.read(1):
            raise ValueError("文件尾不是恰好 4 字节")

    return {
        "file_size": file_size,
        "data_end": data_end,
        "frame_count": frame_count,
        "total_points": total_points,
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
        "footer": footer,
    }


def rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    if not np.isfinite(q).all():
        raise ValueError("四元数含 NaN 或 Inf")

    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("四元数范数为零")

    x, y, z, w = q / norm
    return np.array([
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ], dtype=np.float64)


def pcd_header(point_count: int) -> bytes:
    text = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {point_count}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {point_count}\n"
        "DATA binary\n"
    )
    return text.encode("ascii")


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def selected_local_indices(
    frame_start: int,
    frame_count: int,
    total_points: int,
    output_points: int,
):
    """
    对整个源点流做等宽分层中心采样：
    source_idx(j) = floor((2*j+1)*N/(2*K))
    """
    if output_points == total_points:
        return None

    frame_end = frame_start + frame_count
    j_begin = ceil_div(
        2 * output_points * frame_start,
        total_points,
    ) // 2
    j_end = ceil_div(
        2 * output_points * frame_end,
        total_points,
    ) // 2

    if j_end <= j_begin:
        return np.empty(0, dtype=np.int64)

    j = np.arange(j_begin, j_end, dtype=np.int64)
    source_indices = (
        ((2 * j + 1) * total_points)
        // (2 * output_points)
    )
    local_indices = source_indices - frame_start

    if np.any(local_indices < 0) or np.any(local_indices >= frame_count):
        raise RuntimeError("均匀采样索引计算错误")

    return local_indices


def transform_xyz(
    points: np.ndarray,
    header: dict,
    coordinates: str,
    pose_direction: str,
) -> np.ndarray:
    xyz = np.column_stack(
        (points["x"], points["y"], points["z"])
    ).astype(np.float64, copy=False)

    if coordinates == "local":
        return xyz

    translation = np.array(
        [header["tx"], header["ty"], header["tz"]],
        dtype=np.float64,
    )
    if not np.isfinite(translation).all():
        raise ValueError(
            f"帧 {header['frame_index']} 的平移含 NaN 或 Inf"
        )

    rotation = rotation_matrix(
        header["qx"], header["qy"], header["qz"], header["qw"]
    )

    if pose_direction == "local-to-global":
        return xyz @ rotation.T + translation

    return (xyz - translation) @ rotation


def convert(
    lx_path: Path,
    pcd_path: Path,
    target_points,
    coordinates: str,
    pose_direction: str,
    expected_footer_hex,
):
    lx_path = lx_path.resolve()
    pcd_path = pcd_path.resolve()
    if lx_path == pcd_path:
        raise ValueError("输入和输出不能是同一个文件")

    stats = scan_lx(lx_path)
    total_points = int(stats["total_points"])

    if target_points is None:
        output_points = total_points
    else:
        if target_points <= 0:
            raise ValueError("--target-points 必须大于 0")
        output_points = min(int(target_points), total_points)

    if expected_footer_hex is not None:
        expected = bytes.fromhex(expected_footer_hex)
        if len(expected) != 4:
            raise ValueError("--expected-footer-hex 必须表示 4 字节")
        if stats["footer"] != expected:
            raise ValueError(
                f"文件尾不匹配：实际={stats['footer'].hex()}，"
                f"期望={expected.hex()}"
            )

    pcd_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = Path(str(pcd_path) + ".part")
    if pcd_path.exists():
        raise FileExistsError(f"输出已存在：{pcd_path}")
    if partial_path.exists():
        raise FileExistsError(f"临时输出已存在：{partial_path}")

    header_bytes = pcd_header(output_points)
    expected_size = len(header_bytes) + output_points * PCD_DTYPE.itemsize
    free_bytes = shutil.disk_usage(pcd_path.parent).free
    if free_bytes < expected_size:
        raise OSError(
            f"磁盘空间不足：需要至少 {expected_size} 字节，"
            f"当前可用 {free_bytes} 字节"
        )

    print(f"输入帧数：{stats['frame_count']:,}")
    print(f"输入点数：{total_points:,}")
    print(f"输出点数：{output_points:,}")
    print(f"首时间戳：{stats['first_timestamp']}")
    print(f"末时间戳：{stats['last_timestamp']}")
    print(f"文件尾：{stats['footer'].hex()}")
    print(f"坐标模式：{coordinates}")
    if coordinates == "global":
        print(f"位姿方向：{pose_direction}")

    written_points = 0
    global_point_start = 0

    try:
        with lx_path.open("rb") as source, partial_path.open(
            "xb", buffering=0
        ) as destination:
            destination.write(header_bytes)

            for frame_ordinal in range(stats["frame_count"]):
                header = decode_header(source.read(HEADER_SIZE))
                point_count = int(header["point_count"])
                payload_bytes = point_count * POINT_SIZE
                payload = source.read(payload_bytes)
                if len(payload) != payload_bytes:
                    raise ValueError(
                        f"帧 {header['frame_index']} 点数据读取不完整"
                    )

                points = np.frombuffer(
                    payload,
                    dtype=POINT_DTYPE,
                    count=point_count,
                )
                local_indices = selected_local_indices(
                    global_point_start,
                    point_count,
                    total_points,
                    output_points,
                )

                if local_indices is None:
                    selected = points
                elif local_indices.size == 0:
                    global_point_start += point_count
                    continue
                else:
                    selected = points[local_indices]

                xyz = transform_xyz(
                    selected,
                    header,
                    coordinates,
                    pose_direction,
                )
                if not np.isfinite(xyz).all():
                    raise ValueError(
                        f"帧 {header['frame_index']} 输出坐标含 NaN 或 Inf"
                    )

                rgb_u32 = (
                    (selected["r"].astype(np.uint32) << 16)
                    | (selected["g"].astype(np.uint32) << 8)
                    | selected["b"].astype(np.uint32)
                ).astype("<u4", copy=False)

                output = np.empty(selected.size, dtype=PCD_DTYPE)
                output["x"] = xyz[:, 0].astype("<f4", copy=False)
                output["y"] = xyz[:, 1].astype("<f4", copy=False)
                output["z"] = xyz[:, 2].astype("<f4", copy=False)
                output["rgb"] = rgb_u32.view("<f4")
                destination.write(output.tobytes(order="C"))

                written_points += selected.size
                global_point_start += point_count

                if (
                    frame_ordinal % 500 == 0
                    or frame_ordinal + 1 == stats["frame_count"]
                ):
                    print(
                        f"\r处理帧 {frame_ordinal + 1:,}/"
                        f"{stats['frame_count']:,}，"
                        f"已写点 {written_points:,}/{output_points:,}",
                        end="",
                        flush=True,
                    )

            footer = source.read(4)
            if footer != stats["footer"] or source.read(1):
                raise ValueError("第二遍读取时文件尾不一致")

            destination.flush()
            os.fsync(destination.fileno())

        print()

        if global_point_start != total_points:
            raise RuntimeError(
                f"读取点数不一致：{global_point_start} != {total_points}"
            )
        if written_points != output_points:
            raise RuntimeError(
                f"写入点数不一致：{written_points} != {output_points}"
            )

        actual_size = partial_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"输出大小不一致：{actual_size} != {expected_size}"
            )

        os.replace(partial_path, pcd_path)

    except Exception:
        print(f"\n转换未完成，临时文件保留在：{partial_path}")
        raise

    print(f"完成：{pcd_path}")
    print(f"文件大小：{pcd_path.stat().st_size:,} 字节")


def main():
    parser = argparse.ArgumentParser(
        description="将逐帧 .lx 点云容器合并为二进制 XYZRGB PCD"
    )
    parser.add_argument("input_lx", type=Path, help="输入 .lx 文件")
    parser.add_argument("output_pcd", type=Path, help="输出 .pcd 文件")
    parser.add_argument(
        "--target-points",
        type=int,
        default=None,
        help="按源点流均匀降采样到精确点数；省略时保留全部点",
    )
    parser.add_argument(
        "--coordinates",
        choices=("global", "local"),
        default="global",
        help="global 应用每帧位姿，local 保留帧内局部坐标",
    )
    parser.add_argument(
        "--pose-direction",
        choices=("local-to-global", "global-to-local"),
        default="local-to-global",
        help="头部位姿方向，默认 local-to-global",
    )
    parser.add_argument(
        "--expected-footer-hex",
        default=None,
        help="可选的 4 字节文件尾十六进制值，例如 d0a5e69c",
    )
    args = parser.parse_args()

    convert(
        args.input_lx,
        args.output_pcd,
        args.target_points,
        args.coordinates,
        args.pose_direction,
        args.expected_footer_hex,
    )


if __name__ == "__main__":
    main()
~~~

## 7. 使用示例

### 7.1 保留全部点，合并到全局坐标

~~~powershell
python lx_to_pcd.py "D:\负重赛\MANIFOLD_TS4-20261013-163454.lx" "D:\负重赛\MANIFOLD_TS4-20261013-163454_full_xyzrgb.pcd"
~~~

### 7.2 均匀降采样到精确 2 亿点

~~~powershell
python lx_to_pcd.py "D:\负重赛\MANIFOLD_TS4-20261013-163454.lx" "D:\负重赛\MANIFOLD_TS4-20261013-163454_merged_200m_xyzrgb.pcd" --target-points 200000000
~~~

该采样按整个源点流的记录顺序做等宽分层中心采样：

- 精确保留 200,000,000 点。
- 结果可复现。
- 不需要把全部点载入内存。
- 保持各时间段和各帧的点数比例。

该方式不是三维空间 voxel 降采样。voxel 模式通常不能一次精确命中指定总点数。

### 7.3 只拼接局部坐标，不应用位姿

~~~powershell
python lx_to_pcd.py "input.lx" "local_xyzrgb.pcd" --coordinates local
~~~

### 7.4 严格检查当前样本的文件尾

当前样本观察到的文件尾为 <code>d0a5e69c</code>。该值不应当作所有 LX 文件的固定 magic：

~~~powershell
python lx_to_pcd.py "input.lx" "output.pcd" --expected-footer-hex d0a5e69c
~~~

## 8. 注意事项

1. 程序扫描输入两遍：第一遍统计和校验，第二遍转换并写 PCD。
2. 输出为二进制 PCD。
3. 两亿点的数据区固定为 3,200,000,000 字节，另加 PCD 头。
4. 大文件应存放在 NTFS 或 exFAT；FAT32 无法保存超过 4 GiB 的文件。
5. 专用校正脚本严格按 LX 帧头使用
   <code>xyz_local @ R.T + translation</code> 转换到全局坐标，不读取外部
   位姿文件。本节通用 PCD 转换代码另保留方向选项，默认
   <code>local-to-global</code>。
6. 结果轨迹错误时，应检查四元数顺序、旋转方向和位姿正逆。
7. <code>unknown0</code>、<code>unknown44</code> 和文件尾不参与点云计算。
8. 建议用已确认正确的前几帧 PLY 对照 XYZ、RGB 和包围盒。
