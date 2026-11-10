CUDA_VISIBLE_DEVICES=1 \
PYTHONPATH=/mnt/lky/code/OpenGaFF:${PYTHONPATH} \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python run.py \
    --dataset_path /mnt/lky/data/MT20261009-105908_people_clean_loop_unchanged_COLMAP \
    --segmentation_method sam \
    --sam_ckpt_path /mnt/lky/code/OpenGaFF/ckpt/sam_vit_h_4b8939.pth \
    --encoder clip \
    --start_frame 800 \
    --end_frame 1000 \
    --resolution 512