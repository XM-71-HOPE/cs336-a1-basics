from __future__ import annotations
import csv
import logging
import time
import torch
from torch import nn
import numpy as np
from cs336_basics import layers, optimizers, training_utils, functions
import argparse
from utils import logging_utils

def register_args(parser: argparse.ArgumentParser):

    # metadata
    parser.add_argument(
        "--run-name", type=str,
        default=''
    )

    # datasets
    parser.add_argument(
        "--data-set", type=str,
        default="/home/xm71/projects/cs336/assignments/assignment1-basics/results/tokenized_data/tinystories_train.tks"
    )
    parser.add_argument(
        "--eval-set", type=str,
        default=None
    )

    # model sizes
    parser.add_argument(
        "--context-length", type=int,
        default = 256
    )
    parser.add_argument(
        "--num-layers", type=int,
        default = 4
    )
    parser.add_argument(
        "--num-heads", type=int,
        default=16
    )
    parser.add_argument(
        "--d-model", type = int,
        default=512
    )
    parser.add_argument(
        "--d-ff", type = int,
        default=1344
    )
    parser.add_argument(
        "--rope-theta", type = float,
        default=10000
    )
    parser.add_argument(
        "--batch-size", type = int,
        default = 1,
    )

    # training hyperparams
    parser.add_argument(
        "--step-count", type = int,
        default = 114514
    )
    parser.add_argument(
        "--lr", type = float,
        default=1e-4
    )
    parser.add_argument(
        "--betas", type=float,
        nargs=2,
        default=(0.9, 0.999)
    )
    parser.add_argument(
        "--weight-decay", type = float,
        default=0.1
    )
    parser.add_argument(
        "--device", type=str,
        default='cuda:0'
    )
    # cosine scheduling
    parser.add_argument(
        "--warm-up", type = int,
        default=1
    )
    parser.add_argument(
        "--cos-lr-schedule", action="store_true"
    )
    parser.add_argument(
        "--min-lr", type = float,
        default=1e-5
    )

    # logging
    parser.add_argument(
        "--log-interval", type = int,
        default=1000
    )

    # checkpointing
    parser.add_argument(
        "--checkpoint-path", type = str,
        default="/home/xm71/projects/cs336/assignments/assignment1-basics/results/checkpoints/"
    )
    parser.add_argument(
        "--num-checkpoints", type = int,
        default=1 
    )
    parser.add_argument(
        "--checkpoint-best", action = "store_true"
    )



def main():
    argparser = argparse.ArgumentParser()
    register_args(argparser)
    args = argparser.parse_args()
    if args.run_name: 
        args.run_name += '-'
    logging.basicConfig(
        filename=logging_utils.get_current_log_filename('training/train-' + args.run_name, prepend_log_path=True),
        level=logging.INFO,
        format="[%(levelname)s] %(asctime)s %(message)s",
    )
    args.vocab_size = 10000
    model = layers.TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_heads=args.num_heads,
        rope_theta=args.rope_theta,
        device=args.device,
        dtype=torch.float32
    )
    model.compile()
    opt = optimizers.AdamW(
        model.parameters(),
        lr = args.lr,
        betas = args.betas,
        weight_decay=args.weight_decay,
    )

    dataset = np.memmap(
        args.data_set,
        dtype = np.uint16,
        mode = "r",
    )

    evalset = None if args.eval_set == None else np.memmap(
        args.eval_set,
        dtype = np.uint16,
        mode = "r"
    )
    if evalset is not None:
        eval_batch = training_utils.get_batch(
            evalset,
            batch_size=8,
            context_length=args.context_length,
            device=args.device
        )

    iteration = 0
    start_timer = time.perf_counter()

    csv_path = logging_utils.get_current_log_filename(
        "training/history-" + args.run_name, prepend_log_path=True, file_extension='.csv'
    )

    min_val_loss = torch.inf

    with open(csv_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)
        logging.info(f"related data history: {csv_path}")
        writer.writerow(["step", "elapsed_sec", "train_loss", "val_loss"])

        tot_loss = 0
        while(iteration < args.step_count):
            # model update
            opt.zero_grad()
            batch = training_utils.get_batch(
                dataset,
                batch_size = args.batch_size,
                context_length=args.context_length,
                device = args.device
            )
            step_loss = functions.cross_entropy_loss(
                model(batch[0]), batch[1]
            )
            step_loss.backward()
            tot_loss += step_loss.item()

            if args.cos_lr_schedule:
                lr = optimizers.cosine_lr_schedule(
                    t=iteration + 1,
                    lr_max=args.lr,
                    lr_min=args.min_lr,
                    T_w=args.warm_up,
                    T_c=args.step_count,
                )
                for group in opt.param_groups:
                    group["lr"] = lr

            opt.step()
            iteration+=1

            # logging
            if iteration % args.log_interval == 0:

                if evalset is not None:
                    model.eval()
                    with torch.no_grad():
                        val_loss = functions.cross_entropy_loss(
                            model(eval_batch[0]), eval_batch[1]
                        ).item()
                    model.train()           
                else:
                    val_loss = None
                train_loss = tot_loss / args.log_interval
                tot_loss = 0
                elapsed_time = time.perf_counter() - start_timer
                writer.writerow(
                    [iteration, elapsed_time, train_loss, val_loss]
                )
                logging.info(f"iteration: {iteration}; avr_train_loss: {train_loss}; val_loss: {val_loss}")

                if args.checkpoint_best:
                    if val_loss is None:
                        logging.info("skipping best checkpointing, no val set")
                    else:
                        if val_loss < min_val_loss:
                            logging.info("new best checkpoint")
                            training_utils.save_checkpoint(
                                model,
                                opt,
                                iteration,
                                args.checkpoint_path + "best_checkpoint.pt"
                            )
                            min_val_loss = val_loss
    training_utils.save_checkpoint(
        model,
        opt,
        iteration,
        args.checkpoint_path + "final_checkpoint.pt"
    )

if __name__ == "__main__":
    main()
