import torch

from utils.sh_utils import SH2RGB


def instance_feature_batches(gaussians, attention, opt, chunk_size):
    points = gaussians.get_xyz
    for start in range(0, len(points), chunk_size):
        selection = slice(start, min(start + chunk_size, len(points)))
        if gaussians.mlp is None:
            instance_features = gaussians.get_ins_feature()[selection]
        else:
            instance_features = gaussians.get_ins_feature(selection)
        if opt.use_rgb:
            rgb = SH2RGB(gaussians.get_features_dc[selection, 0])
            instance_features = torch.cat(
                (attention.rgb_embed(rgb.reshape(-1, 3)), instance_features), dim=-1
            )
        if opt.use_geometry:
            instance_features = torch.cat((instance_features, attention.PEn(points[selection])), dim=-1)
        yield selection, instance_features.float()


def infer_language_features(gaussians, attention, opt, chunk_size=8192):
    features = None
    with torch.inference_mode():
        points = gaussians.get_xyz
        for selection, instance_features in instance_feature_batches(gaussians, attention, opt, chunk_size):
            output, _ = attention.inference(instance_features)
            batch = output["vl"].detach().cpu()
            if features is None:
                features = torch.empty((len(points), batch.shape[1]), dtype=batch.dtype)
            features[selection] = batch
    if features is None:
        raise ValueError("Gaussian checkpoint is empty")
    return features
