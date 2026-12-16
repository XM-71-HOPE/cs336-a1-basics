uv run ../../tools/plot_csv.py \
  --x step --y train_loss val_loss \
  --run "LR 1e-4" log/training/history-1e-4-lr-1214164911.csv \
  --run "LR 1e-3" log/training/history-1e-3-lr-1214170616.csv \
  --run "LR 1e-5" log/training/history-1e-5-lr-1214175458.csv \
  --run "LR 1e-2" log/training/history-1e-2-lr-1214172322.csv \
  --run "Cosine schedule" log/training/history-cos-lr-1214190125.csv \
  -o results/plots/val-and-train-loss-by-step.png