from __future__ import annotations
import torch
from torch import nn
import numpy as np
from cs336_basics import layers, optimizers, training_utils, functions
import argparse

def register_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--data-set", type=str,
        default="/home/xm71/projects/cs336/assignments/assignment1-basics/results/tokenized_data/tinystories_train.tks"
    )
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
    parser.add_argument(
        "--step-count", type = int,
        default = 114514
    )
    parser.add_argument(
        "--lr", type = float,
        default=1e-4
    )
    parser.add_argument(
        "--warm-up", type = int,
        default=1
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


def main():
    argparser = argparse.ArgumentParser()
    args = argparser.parse_args()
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
    opt = optimizers.AdamW(
        model.parameters(),
        betas = args.betas,
        weight_decay=args.weight_decay
    )

    dataset = np.memmap(
        args.data_set,
        dtype = np.uint16,
        mode = "r",
    )

    iteration = 0
    while(iteration < args.step_count):
        opt.zero_grad()
        batch = training_utils.get_batch(
            dataset,
            batch_size = args.batch_size,
            context_length=args.context_length,
            device = args.device
        )
        loss = functions.cross_entropy_loss(
            model(batch[0]), batch[1]
        )
        loss.backward()
        opt.step()
    

if __name__ == "__main__":
    main()
