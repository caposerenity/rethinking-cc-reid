#sleep 8h
CUDA_VISIBLE_DEVICES=4,5,6,7 python main.py --logdir runs/reid-p2p-control \
               --base tryon/ccvid.yaml \
               --train \
               --scale_lr False \
               --name ccvid
               
# CUDA_VISIBLE_DEVICES=4,5,6,7 python main.py --logdir runs/reid-p2p-control \
#                --name best_ltcc_npair6_bs64x2_100ep_4gpu \
#                --base tryon/reid-tryon-256x128-bag-smaller-ltcc.yaml \
#                --train \
#                --scale_lr False
