# omitted flags, put them back if needed
    # --warm-up 1 \
    # --cos-lr-schedule \
    # --min-lr = 1e-5 \

echo "now running 1e-4"
mkdir -p results/checkpoints/1e-4-lr
python scripts/training_loop.py \
    --run-name "1e-4-lr"\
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
    --checkpoint-path results/checkpoints/1e-4-lr/ 

echo "now running 1e-3"
mkdir -p results/checkpoints/1e-3-lr
python scripts/training_loop.py \
    --run-name "1e-3-lr"\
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
    --lr 1e-3 \
    --betas 0.9 0.999 \
    --weight-decay 0.1 \
    --device cuda:0 \
    --log-interval 400 \
    --checkpoint-path results/checkpoints/1e-3-lr/ 

echo "now running 1e-2"
mkdir -p results/checkpoints/1e-2-lr
python scripts/training_loop.py \
    --run-name "1e-2-lr"\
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
    --lr 1e-2 \
    --betas 0.9 0.999 \
    --weight-decay 0.1 \
    --device cuda:0 \
    --log-interval 400 \
    --checkpoint-path results/checkpoints/1e-2-lr/ 

echo "now running 1e-5"
mkdir -p results/checkpoints/1e-5-lr
python scripts/training_loop.py \
    --run-name "1e-5-lr"\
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
    --lr 1e-5 \
    --betas 0.9 0.999 \
    --weight-decay 0.1 \
    --device cuda:0 \
    --log-interval 400 \
    --checkpoint-path results/checkpoints/1e-5-lr/ 