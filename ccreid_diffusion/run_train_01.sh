CUDA_VISIBLE_DEVICES=2,3 python main.py --logdir runs/reid-p2p-control \
               --name best_openpose_warpca_background_cleandata_1024seg_ep60_384x192_full_debug \
               --base tryon/reid-tryon-384x192-bag-smaller-warpca-background-full-1024seg.yaml \
               --train \
               --scale_lr False
