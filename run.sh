CUDA_VISIBLE_DEVICES=0 \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
# python train_abs.py \
#     -s /root/autodl-fs/MT20261102-152123_origin_joint_20M_COLMAP \
#     -m output/MT20261102-152123_block_1202 \
#     --encoder clip \
#     --ckpt_path output/MT20261102-152123_block_1202/ckpt10000 \
#     --downsample_factor 2

python train_semantic.py \
    -s /root/autodl-fs/MT20261102-152123_origin_joint_20M_COLMAP \
    -m output/MT20261102-152123_block_1202_semantic \
    --encoder siglip \
    -r 4 \
    --ckpt_path output/MT20261102-152123_block_1202/ckpt10000

# render
# CUDA_VISIBLE_DEVICES=1 \
# TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
# python -m vis.scene_render_sequences \
#   -s /root/autodl-fs/MT20261011-174736_loop_people_clean_COLMAP \
#   -m output/MT20261011-174736_no_densification \
#   --scene_name MT20261011-174736_no_densification \
#   --gaussian_ckpt output/MT20261011-174736_no_densification \
#   --attn_ckpt output/MT20261011-174736_no_densification \
#   --level l \
#   --output_mode mp4

# viewer
# CUDA_VISIBLE_DEVICES=1 \
# TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
# python -m vis.interactive_feature_viewer.app \
#   --gaussian-checkpoint output/MT20261011-174736_no_densification/l/ckpt30000/gaussians.pth \
#   --attention-checkpoint output/MT20261011-174736_no_densification/l/ckpt_attn10000

# navigation viewer
# CUDA_VISIBLE_DEVICES=1 \
# TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
# python -m vis.navigation_viewer.app \
#   --gaussian-checkpoint output/MT20261011-174736_no_densification/l/ckpt30000/gaussians.pth \
#   --attention-checkpoint output/MT20261011-174736_no_densification/l/ckpt_attn10000