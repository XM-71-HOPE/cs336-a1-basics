import math
import random
import torch
from cs336_basics import optimizers
from tokenizer.pretokenizer import PreTokenizer
from tokenizer.tokenizer import BPETokenizer, BPETrainer, BytesPair, Tokenized
from utils import constants, logging_utils, io_utils
from torch import nn
import logging
import time
from pathlib import Path

sample_nums = 50

# load two tokenizers
tokenized_trainer = BPETrainer()
tokenized_trainer.read_tokenized_from_pkl("./results/tokenized_tinystories_perf.pkl")

assert tokenized_trainer.tokenized is not None
tinystories_tokenizer = BPETokenizer(
    tokenized_trainer.tokenized.vocab,
    tokenized_trainer.tokenized.merge,
    ["<|endoftext|>"],
)

tokenized_trainer = BPETrainer()
tokenized_trainer.read_tokenized_from_pkl("./results/tokenized_owt_perf.pkl")

assert tokenized_trainer.tokenized is not None
owt_tokenizer = BPETokenizer(
    tokenized_trainer.tokenized.vocab,
    tokenized_trainer.tokenized.merge,
    ["<|endoftext|>"],
)

# sample text from two sources
pretokenizer = PreTokenizer(
    constants.REGEX_PATTERN,
    ["<|endoftext|>"],
)

tinystories_eots = pretokenizer._find_eofs_complete(
    "./data/TinyStoriesV2-GPT4-train.txt",
    desired_raw_split_num=16,
    process_nums=16,
    split_nums_per_work=1
)

owt_eots = pretokenizer._find_eofs_complete(
    "./data/owt_train.txt",
    desired_raw_split_num=16,
    process_nums=16,
    split_nums_per_work=1
)

def generate_samples(
    input_path: str,
    eots: list[tuple[int, int]],
    sample_nums: int
):
    res = []
    with open(
        input_path,
        mode="rb"
    ) as f:
        f.seek(0)
        for i in range(sample_nums):
            next_eot = eots[i]
            res.append(f.read(next_eot[0] - f.tell()).decode())
            f.seek(next_eot[1])
    return res

owt_samples = generate_samples(
    "./data/owt_train.txt",
    owt_eots,
    sample_nums
)

tinystories_samples = generate_samples(
    "./data/TinyStoriesV2-GPT4-train.txt",
    tinystories_eots,
    sample_nums
)

# print(owt_samples)
# print(tinystories_samples)

# owt_tokens = []
# owt_comp_ratios = []
# tinystories_tokens = []
# tinystories_comp_ratios = []

# for i in range(sample_nums):
#     owt_tokens.append(tinystories_tokenizer.encode(owt_samples[i]))
#     tinystories_tokens.append(owt_tokenizer.encode(tinystories_samples[i]))
#     owt_comp_ratios.append(len(owt_samples[i].encode()) / len(owt_tokens[i]))
#     tinystories_comp_ratios.append(len(tinystories_samples[i].encode()) / len(tinystories_tokens[i]))

# # print(owt_tokens)
# # print(tinystories_tokens)
# print(sum(tinystories_comp_ratios) / 10)
# print(sum(owt_comp_ratios) / 10)

st_time = time.perf_counter()
for token_ids in owt_tokenizer.encode_iterable(owt_samples):
    pass
ed_time = time.perf_counter()

total_len = sum(len(s.encode()) for s in owt_samples)
throughput = total_len / (ed_time - st_time)

print(f"time spent tokenizing samples:{ed_time - st_time}")
print(f"throughput: {throughput}")