echo "now running 1e-4 compile"
mkdir -p results/checkpoints/1e-4-compile
python scripts/training_loop.py \
    --run-name "1e-4-compile"\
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
    --checkpoint-path results/checkpoints/1e-4-compile/ 

echo "now running 1e-1"
mkdir -p results/checkpoints/1e-1-lr
python scripts/training_loop.py \
    --run-name "1e-1-lr"\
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
    --lr 1e-1 \
    --betas 0.9 0.999 \
    --weight-decay 0.1 \
    --device cuda:0 \
    --log-interval 400 \
    --checkpoint-path results/checkpoints/1e-1-lr/ 

echo "now running 1e-0"
mkdir -p results/checkpoints/1e-0-lr
python scripts/training_loop.py \
    --run-name "1e-0-lr"\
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
    --lr 1.0 \
    --betas 0.9 0.999 \
    --weight-decay 0.1 \
    --device cuda:0 \
    --log-interval 400 \
    --checkpoint-path results/checkpoints/1e-0-lr/ 

echo "now running cos schedule 1e-3 5e-5"
mkdir -p results/checkpoints/cos-lr
python scripts/training_loop.py \
    --run-name "cos-lr"\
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
    --cos-lr-schedule \
    --warm-up 100 \
    --min-lr 5e-5 \
    --checkpoint-path results/checkpoints/cos-lr/ 