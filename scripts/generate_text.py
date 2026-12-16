from __future__ import annotations
from cs336_basics import training_utils, layers, functions, optimizers

import torch
from torch import nn

from tokenizer.tokenizer import BPETrainer, PerfBPETokenizer

def main():
    model = layers.TransformerLM(
        vocab_size=10000,
        context_length=256,
        num_layers=4,
        d_model=512,
        d_ff=1344,
        num_heads=16,
        rope_theta=10000,
        device='cuda:0', # type: ignore
        dtype=torch.float32
    )

    training_utils.load_checkpoint(
        "./results/checkpoints/cos-lr/final_checkpoint.pt",
        model=model
    )

    tokenized_path = "./results/tokenized_tinystories_perf.pkl"
    tokenized_trainer = BPETrainer()
    tokenized_trainer.read_tokenized_from_pkl(tokenized_path)

    assert tokenized_trainer.tokenized is not None
    tokenizer = PerfBPETokenizer(
        tokenized_trainer.tokenized.vocab,
        tokenized_trainer.tokenized.merge,
        special_tokens=["<|endoftext|>"],
        num_cache_pretokens=100000
    )

    while True:
        prompt = input("please enter prompt (/help for help): ")
        match prompt:
            case "/help":
                print("/help -> show this help")
                print("/exit -> exit the program")
            case "/exit":
                break
            case _:
                prefill = tokenizer.encode(prompt)
                prefill = torch.tensor(prefill, device='cuda:0', dtype = torch.long)
                generated, token_cnt = tokens = model.decode(
                    prefill, # type: ignore
                    max_tokens=256,
                    temperature=-1.,
                    top_p=0.9
                )
                decoded = tokenizer.decode(generated)
                print(decoded)
                print(f"tokens generate: {token_cnt}")

    print("Program exit")

if __name__ == "__main__":
    main()