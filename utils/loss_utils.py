#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp, isfinite, sqrt
try:
    from diff_gaussian_rasterization._C import fusedssim, fusedssim_backward
except:
    pass

C1 = 0.01 ** 2
C2 = 0.03 ** 2

class FusedSSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2):
        ssim_map = fusedssim(C1, C2, img1, img2)
        ctx.save_for_backward(img1.detach(), img2)
        ctx.C1 = C1
        ctx.C2 = C2
        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2 = ctx.saved_tensors
        C1, C2 = ctx.C1, ctx.C2
        grad = fusedssim_backward(C1, C2, img1, img2, opt_grad)
        return None, None, grad, None

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def _haar_decompose(image):
    height, width = image.shape[-2:]
    if height % 2 or width % 2:
        image = F.pad(image, (0, width % 2, 0, height % 2), mode="replicate")
    a = image[..., 0::2, 0::2]
    b = image[..., 0::2, 1::2]
    c = image[..., 1::2, 0::2]
    d = image[..., 1::2, 1::2]
    return (
        (a + b + c + d) * 0.5,
        (a - b + c - d) * 0.5,
        (a + b - c - d) * 0.5,
        (a - b - c + d) * 0.5,
    )


def _validate_frequency_weights(weights):
    if len(weights) != 3 or any(not isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Frequency weights must contain three finite, non-negative values")


def wavelet_high_frequency_loss(network_output, gt, weights=(0.1, 0.6, 0.3)):
    """Two-level Haar loss weighted by low, medium, and high frequency."""
    if network_output.shape != gt.shape or network_output.ndim not in (3, 4):
        raise ValueError("Wavelet loss expects matching CHW or NCHW images")
    if min(network_output.shape[-2:]) < 4:
        raise ValueError("Two-level wavelet loss requires images at least 4x4")
    _validate_frequency_weights(weights)

    rendered_low1, *rendered_high1 = _haar_decompose(network_output)
    target_low1, *target_high1 = _haar_decompose(gt)
    rendered_low2, *rendered_high2 = _haar_decompose(rendered_low1)
    target_low2, *target_high2 = _haar_decompose(target_low1)
    low_loss = l1_loss(rendered_low2, target_low2)
    medium_loss = sum(l1_loss(a, b) for a, b in zip(rendered_high2, target_high2)) / 3.0
    high_loss = sum(l1_loss(a, b) for a, b in zip(rendered_high1, target_high1)) / 3.0
    return weights[0] * low_loss + weights[1] * medium_loss + weights[2] * high_loss


def masked_wavelet_detail_loss(network_output, gt, mask=None, noise_multiplier=3.0, noise_floor=0.01):
    """Compare noise-thresholded GT detail with rendered two-level Haar coefficients."""
    if network_output.shape != gt.shape or network_output.ndim != 3:
        raise ValueError("Wavelet detail loss expects matching CHW images")
    if min(gt.shape[-2:]) < 4:
        raise ValueError("Wavelet detail loss requires images at least 4x4")
    if not isfinite(noise_multiplier) or noise_multiplier < 0 or not isfinite(noise_floor) or noise_floor < 0:
        raise ValueError("Wavelet noise multiplier and floor must be finite and non-negative")
    if mask is None:
        mask = torch.ones(gt.shape[-2:], dtype=torch.bool, device=gt.device)
    if mask.shape != gt.shape[-2:] or mask.dtype != torch.bool or mask.device != gt.device:
        raise ValueError("Wavelet mask must be a boolean HW tensor on the image device")

    def valid_blocks(valid):
        height, width = valid.shape
        valid = F.pad(valid, (0, width % 2, 0, height % 2), value=False)
        return (valid[0::2, 0::2] & valid[0::2, 1::2]
                & valid[1::2, 0::2] & valid[1::2, 1::2])

    valid_high = valid_blocks(mask)
    valid_medium = valid_blocks(valid_high)
    target_low, *target_high = _haar_decompose(gt.detach())
    _, *target_medium = _haar_decompose(target_low)
    output_low, *output_high = _haar_decompose(network_output)
    _, *output_medium = _haar_decompose(output_low)

    diagonal = target_high[2][:, valid_high].abs()
    if diagonal.numel() == 0:
        return network_output.sum() * 0
    noise_sigma = diagonal.median() / 0.67448975
    threshold = torch.maximum(noise_sigma * noise_multiplier, gt.new_tensor(noise_floor))

    def detail_loss(output_bands, target_bands, valid):
        count = valid.sum().clamp_min(1) * gt.shape[0] * len(target_bands)
        loss = network_output.new_zeros(())
        for output, target in zip(output_bands, target_bands):
            clean_target = target.sign() * (target.abs() - threshold).clamp_min(0)
            selected = valid.unsqueeze(0) & (target.abs() > threshold)
            loss = loss + ((output - clean_target).abs() * selected).sum()
        return loss / count

    return (2 * detail_loss(output_medium, target_medium, valid_medium)
            + detail_loss(output_high, target_high, valid_high)) / 3


def fft_high_frequency_loss(network_output, gt, weights=(0.1, 0.6, 0.3)):
    """Complex FFT loss over equally spaced low, medium, and high radial bands."""
    if network_output.shape != gt.shape or network_output.ndim not in (3, 4):
        raise ValueError("FFT loss expects matching CHW or NCHW images")
    height, width = network_output.shape[-2:]
    if min(height, width) < 4:
        raise ValueError("Three-band FFT loss requires images at least 4x4")
    _validate_frequency_weights(weights)

    if network_output.dtype in (torch.float16, torch.bfloat16):
        network_output = network_output.float()
    if gt.dtype in (torch.float16, torch.bfloat16):
        gt = gt.float()
    rendered_spectrum = torch.fft.fft2(network_output, dim=(-2, -1), norm="ortho")
    target_spectrum = torch.fft.fft2(gt, dim=(-2, -1), norm="ortho")
    difference = (rendered_spectrum - target_spectrum).abs()
    freq_y = torch.fft.fftfreq(height, device=difference.device, dtype=difference.dtype)
    freq_x = torch.fft.fftfreq(width, device=difference.device, dtype=difference.dtype)
    radius = torch.sqrt(freq_y[:, None].square() + freq_x[None, :].square()) / sqrt(0.5)
    bands = (radius < 1 / 3, (radius >= 1 / 3) & (radius < 2 / 3), radius >= 2 / 3)
    return sum(weight * difference[..., band].mean() for weight, band in zip(weights, bands))


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True, mask=None):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    if mask is None:
        return _ssim(img1, img2, window, window_size, channel, size_average)
    return _ssim(img1, img2, window, window_size, channel, size_average=False, mask=mask)

def _ssim(img1, img2, window, window_size, channel, size_average=True, mask=None):
    padding = window_size // 2
    if mask is None:
        mu1 = F.conv2d(img1, window, padding=padding, groups=channel)
        mu2 = F.conv2d(img2, window, padding=padding, groups=channel)
        sigma1_sq = F.conv2d(img1 * img1, window, padding=padding, groups=channel) - mu1.pow(2)
        sigma2_sq = F.conv2d(img2 * img2, window, padding=padding, groups=channel) - mu2.pow(2)
        sigma12 = F.conv2d(img1 * img2, window, padding=padding, groups=channel) - mu1 * mu2
    else:
        if img1.ndim == 3:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            mask = torch.broadcast_to(mask, (1, img1.shape[-2], img1.shape[-1]))
        elif img1.ndim == 4:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.ndim == 3:
                mask = mask.unsqueeze(1)
            mask = torch.broadcast_to(mask, (img1.shape[0], 1, img1.shape[-2], img1.shape[-1]))
        else:
            raise ValueError(f"Expected 3D or 4D images for masked SSIM, got {img1.ndim}D")

        mask = mask.to(device=img1.device, dtype=img1.dtype)
        mask_window = window[:1]
        weight_sum = F.conv2d(mask, mask_window, padding=padding).clamp_min(1e-12)
        masked_img1 = img1 * mask
        masked_img2 = img2 * mask
        mu1 = F.conv2d(masked_img1, window, padding=padding, groups=channel) / weight_sum
        mu2 = F.conv2d(masked_img2, window, padding=padding, groups=channel) / weight_sum
        sigma1_sq = F.conv2d(masked_img1 * img1, window, padding=padding, groups=channel) / weight_sum - mu1.pow(2)
        sigma2_sq = F.conv2d(masked_img2 * img2, window, padding=padding, groups=channel) / weight_sum - mu2.pow(2)
        sigma12 = F.conv2d(masked_img1 * img2, window, padding=padding, groups=channel) / weight_sum - mu1 * mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if mask is not None:
        if mask.ndim == ssim_map.ndim - 1:
            mask = mask.unsqueeze(-3)
        mask = torch.broadcast_to(mask.to(device=ssim_map.device, dtype=ssim_map.dtype), ssim_map.shape)
        return (ssim_map * mask).sum() / mask.sum().clamp_min(1)

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def fast_ssim(img1, img2):
    ssim_map = FusedSSIMMap.apply(C1, C2, img1, img2)
    return ssim_map.mean()


def contrastive_clustering_loss(instance_features, gt_instance_masks):
    # hyperparameter, todo
    min_pixnum = 20
    
    valid_mask_idx = gt_instance_masks >= 0
    gt_valid_mask = gt_instance_masks[valid_mask_idx].long()
    ins_feat = instance_features[valid_mask_idx.squeeze(), :]
    
    ins_feat = ins_feat / (torch.norm(ins_feat, dim=-1, keepdim=True) + 1e-6).detach()
    
    # constrastive clustering
    cluster_ids, cnums_all = torch.unique(gt_valid_mask, return_counts=True)
    cluster_ids = cluster_ids[cnums_all > min_pixnum]  # filter
    cnums = cnums_all[cnums_all > min_pixnum]
    cnum = cluster_ids.shape[0] # cluster number
    
    # mean feature
    cluster_masks = (gt_valid_mask.unsqueeze(0) == cluster_ids.unsqueeze(1)).float()
    sum_features = torch.matmul(ins_feat.t(), cluster_masks.t()) 
    u_list = sum_features / cnums.unsqueeze(0).float()
    
    # temperature
    expanded_u_list = torch.matmul(u_list, cluster_masks)
    norms = torch.norm(ins_feat.t() - expanded_u_list, dim=0, keepdim=True)
    masked_norms = norms * cluster_masks
    phi_list = masked_norms.sum(dim=1) / (cnums * torch.log(cnums + 10) + 1e-6)
    #phi_list = phi_list.squeeze()
    u_list = u_list.t()
    
    phi_list = torch.clip(phi_list * 10, min=0.5, max=1.0)
    phi_list = phi_list.detach()
    
    loss = 0.0
    for i in range(cnum):
        
        cluster_mask = cluster_masks[i]
        cluster_features = ins_feat[cluster_mask.bool(), :]
        centroid = u_list[i, :].unsqueeze(1)
        
        positive_sim = torch.exp(torch.sum(cluster_features.T * centroid, dim=0) / phi_list[i])
        all_sims = torch.exp(torch.matmul(cluster_features, u_list.T) / phi_list.T)
        
        log = -torch.log(positive_sim / (all_sims[:, :].sum(dim=1, keepdim=True) + 1e-6))
        cluster_loss = torch.sum(log.mean(dim=1))
        loss += cluster_loss
        
    loss /= len(u_list)
    return loss

def get_cluster_centroids(
    instance_features,   # [N, D]
    gt_instance_masks,   # [N]
):
    valid = gt_instance_masks >= 0
    instance_features = instance_features[valid]
    gt_instance_masks = gt_instance_masks[valid]

    device = instance_features.device
    N, D = instance_features.shape

    unique_ids, inverse_indices = torch.unique(
      gt_instance_masks, return_inverse=True
    )
    K = unique_ids.size(0)

    centroids = torch.zeros((K, D), device=device, dtype=instance_features.dtype)
    counts = torch.zeros(K, device=device, dtype=instance_features.dtype)

    centroids.index_add_(0, inverse_indices, instance_features)

    ones = torch.ones(N, device=device, dtype=instance_features.dtype)
    counts.index_add_(0, inverse_indices, ones)

    centroids = centroids / counts.clamp_min(1e-6).unsqueeze(1)

    return centroids


def contrastive_clustering_loss_fast(
    instance_features,
    gt_instance_masks,
    min_pixnum=30,
    normalize=True,
    eps=1e-6,
):
    device = instance_features.device

    valid = gt_instance_masks >= 0
    feats = instance_features[valid]
    labels_raw = gt_instance_masks[valid]

    if feats.numel() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    cluster_ids, counts_all = torch.unique(labels_raw, return_counts=True)
    keep = counts_all > min_pixnum
    cluster_ids = cluster_ids[keep]

    if cluster_ids.numel() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # label -> [0, K-1]
    label_map = torch.full_like(labels_raw, -1)
    for i, cid in enumerate(cluster_ids):
        label_map[labels_raw == cid] = i

    valid = label_map >= 0
    feats = feats[valid]
    labels = label_map[valid]

    K = cluster_ids.numel()
    C = feats.shape[1]

    # centroids
    centroids = torch.zeros(K, C, device=device)
    centroids.index_add_(0, labels, feats)

    counts = torch.bincount(labels, minlength=K).float()
    counts_clamped = counts.clamp_min(1.0)

    centroids = centroids / counts_clamped[:, None]

    # intra-cluster distance
    diff = feats - centroids[labels]
    norms = diff.norm(dim=1)

    phi = torch.zeros(K, device=device)
    phi.index_add_(0, labels, norms)

    denom = counts_clamped * torch.log1p(counts_clamped)
    phi = phi / (denom + eps)
    phi = (phi * 10.0).clamp(0.5, 1.0).detach()

    # InfoNCE
    centroids_dir = F.normalize(centroids, dim=1)
    feats_dir = F.normalize(feats, dim=1)
    logits = feats_dir @ centroids_dir.T
    logits = logits / phi.unsqueeze(0)
    pixel_loss = F.cross_entropy(logits, labels, reduction='none')

    # final loss
    cc_loss = pixel_loss.mean()

    amplitude_loss = l1_loss(feats, centroids[labels].detach())
    # amplitude_loss = (instance_features.norm(dim=1) - 1.0).abs().mean()

    return cc_loss


def consistency_loss(
    instance_features,
    gt_instance_masks,
    min_pixnum=30,
):
    device = instance_features.device

    valid = gt_instance_masks >= 0
    feats = instance_features[valid]
    labels_raw = gt_instance_masks[valid]

    if feats.numel() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    cluster_ids, counts_all = torch.unique(labels_raw, return_counts=True)
    keep = counts_all > min_pixnum
    cluster_ids = cluster_ids[keep]

    if cluster_ids.numel() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # label -> [0, K-1]
    label_map = torch.full_like(labels_raw, -1)
    for i, cid in enumerate(cluster_ids):
        label_map[labels_raw == cid] = i

    valid = label_map >= 0
    feats = feats[valid]
    labels = label_map[valid]

    K = cluster_ids.numel()
    C = feats.shape[1]

    # centroids
    centroids = torch.zeros(K, C, device=device)
    centroids.index_add_(0, labels, feats)

    counts = torch.bincount(labels, minlength=K).float()
    counts_clamped = counts.clamp_min(1.0)

    centroids = centroids / counts_clamped[:, None]

    return l1_loss(feats, centroids[labels].detach())


def uniformity_loss(feats):
    feats = F.normalize(feats, dim=1)
    pdist = torch.pdist(feats, p=2).pow(2)
    return torch.log(1 + torch.exp(-2 * pdist).mean())


def cosine_similarity(predicted, target):    
    D = predicted.shape[-1]

    # cosine_sim = F.cosine_similarity(predicted.reshape(-1, D), target.reshape(-1, D), dim=-1)
    cosine_sim = F.cosine_similarity(F.normalize(predicted.reshape(-1, D), dim=-1), F.normalize(target.reshape(-1, D), dim=-1), dim=-1)
    cosine_distance = 1 - cosine_sim

    loss = cosine_distance.mean()
    return loss


def similarity_loss(slots, margin=0.3):
    slots = F.normalize(slots, dim=-1)
    sim = torch.matmul(slots, slots.T)
    sim_loss = F.relu(torch.abs(sim - torch.eye(sim.size(0), device=sim.device)) - margin).mean()
    return sim_loss


def entropy_loss(attn_weights: torch.Tensor, eps: float = 1e-8, reduction: str = 'mean') -> torch.Tensor:
    """
    Compute the entropy of a probability distribution and return a scalar loss (to be minimized).
        :param attn_weights (Tensor): attention weights, shape (B, H, W, N), where sum over the last dim is 1.
        :param eps (float): small constant for numerical stability in log.
        :param reduction (str): 'none' | 'mean' | 'sum'
            - 'none': returns entropy per probability vector, shape (...)
            - 'mean': returns averaged scalar
            - 'sum' : returns summed scalar
    
    Returns: Tensor: scalar (if reduction is 'mean' or 'sum') or Tensor of shape (...) for 'none'.
    """
    # p * log(p)
    ent = - (attn_weights * torch.log(attn_weights + eps)).sum(dim=-1) # Shape: (B, H, W)
    
    if reduction == 'none':
        return ent
    elif reduction == 'sum':
        return ent.sum()
    elif reduction == 'mean':
        return ent.mean()
    else:
        raise ValueError(f"reduction must be one of ['none','mean','sum'], got {reduction}")

        