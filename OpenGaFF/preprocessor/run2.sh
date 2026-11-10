CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/mnt/lky/code/OpenGaFF:${PYTHONPATH} \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python run.py \
    --dataset_path /mnt/lky/data/MT20261009-105908_people_clean_loop_unchanged_COLMAP \
    --segmentation_method sam \
    --sam_ckpt_path /mnt/lky/code/OpenGaFF/ckpt/sam_vit_h_4b8939.pth \
    --encoder clip \
    --start_frame 200 \
    --end_frame 400 \
    --resolution 512