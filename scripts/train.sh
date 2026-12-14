mkdir -p log/training results/checkpoints

python scripts/training_loop.py \
    --data-set results/tokenized_data/tinystories_train.tks \
    --eval-set results/tokenized_data/tinystories_valid.tks \
    --context-length 256 \
    --num-layers 4 \
    --num-heads 16 \
    --d-model 512 \
    --d-ff 1344 \
    --rope-theta 10000 \
    --batch-size 1 \
    --step-count 114514 \
    --lr 1e-4 \
    --warm-up 1 \
    --betas 0.9 0.999 \
    --weight-decay 0.1 \
    --device cuda:0 \
    --log-interval 1000 \
    --checkpoint-path results/checkpoints/ \
    --num-checkpoints 1