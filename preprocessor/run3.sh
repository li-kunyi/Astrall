CUDA_VISIBLE_DEVICES=0 \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python run.py \
    --dataset_path /root/autodl-fs/MT20261102-152123_origin_joint_20M_COLMAP \
    --segmentation_method sam \
    --sam_ckpt_path /root/autodl-tmp/OpenGaFF/ckpt/sam_vit_h_4b8939.pth \
    --encoder siglip \
    --start_frame 4000 \
    --end_frame 6000 \
    --kf_every 10 \
    --resolution 512