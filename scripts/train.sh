mkdir -p log/training results/checkpoints

# omitted flags, put them back if needed
    # --warm-up 1 \
    # --cos-lr-schedule \
    # --min-lr = 1e-5 \
python scripts/training_loop.py \
    --data-set results/tokenized_data/tinystories_train.tks \
    --eval-set results/tokenized_data/tinystories_valid.tks \
    --context-length 256 \
    --num-layers 4 \
    --num-heads 16 \
    --d-model 512 \
    --d-ff 1344 \
    --rope-theta 10000 \
    --batch-size 8 \
    --step-count 20000 \
    --lr 1e-4 \
    --betas 0.9 0.999 \
    --weight-decay 0.1 \
    --device cuda:0 \
    --log-interval 400 \
    --checkpoint-path results/checkpoints/ \
    --num-checkpoints 1     #currently useless