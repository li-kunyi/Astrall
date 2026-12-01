def select_frame_range(file_names, start_frame=0, end_frame=None, kf_every=1):
    frame_count = len(file_names)
    if kf_every < 1:
        raise ValueError(f"kf_every must be positive, got {kf_every}")
    if start_frame < 0:
        raise ValueError(f"start_frame must be non-negative, got {start_frame}")
    if end_frame is None:
        end_frame = frame_count - 1
    if end_frame < start_frame:
        raise ValueError(
            f"end_frame ({end_frame}) must be greater than or equal to "
            f"start_frame ({start_frame})"
        )
    if start_frame >= frame_count or end_frame >= frame_count:
        raise ValueError(
            f"Frame range {start_frame}-{end_frame} is outside the dataset "
            f"with {frame_count} frames (valid indices: 0-{frame_count - 1})"
        )
    return file_names[start_frame : end_frame + 1 : kf_every]
