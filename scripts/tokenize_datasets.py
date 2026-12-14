import math
import random
from typing import Iterator
import torch
from cs336_basics import optimizers
from tokenizer.pretokenizer import PreTokenizer
from tokenizer.tokenizer import BPETokenizer, BPETrainer, BytesPair, PerfBPETokenizer, Tokenized
from utils import constants, logging_utils, io_utils
from torch import nn
import logging
import time
import numpy as np
from pathlib import Path

logging.basicConfig(
    filename=logging_utils.get_current_log_filename('tokenize-', prepend_log_path=True),
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s %(message)s",
)

special_tokens = ["<|endoftext|>"]
# data = "./data/TinyStoriesV2-GPT4-train.txt"
# tokenized_path = "./results/tokenized_tinystories_perf.pkl"
# output_path = "./results/tokenized_data/" + "tinystories_train.tks"
data = "./data/owt_train.txt"
tokenized_path = "./results/tokenized_owt_perf.pkl"
output_path = "./results/tokenized_data/" + "owt_train.tks"
logging.info(f"currently working on: {data}")

tokenized_trainer = BPETrainer()
tokenized_trainer.read_tokenized_from_pkl(tokenized_path)

assert tokenized_trainer.tokenized is not None
tokenizer = PerfBPETokenizer(
    tokenized_trainer.tokenized.vocab,
    tokenized_trainer.tokenized.merge,
    special_tokens=special_tokens,
    num_cache_pretokens=100000
)


def document_generator(input_path: str, special_tokens: list[str]) -> Iterator[str]:
    pretokenizer = PreTokenizer(
        pattern=constants.REGEX_PATTERN,
        special_tokens=special_tokens,
    )
    if constants.DEBUG.value == "PROFILING":
        timer = time.perf_counter()
    eots = pretokenizer._find_eofs_complete(
        input_path, desired_raw_split_num=16, process_nums=16, split_nums_per_work=1
    )
    if constants.DEBUG.value == "PROFILING":

        logging.debug(f"time spent splitting: {time.perf_counter() - timer}")
    
    logging.info(f"eot nums (approximate document nums): {len(eots)}")

    with open(input_path, "rb") as f:
        for i in range(len(eots)):
            next_eot = eots[i]
            yield f.read(next_eot[1] - f.tell()).decode()
        final = f.read()
        if not final:
            return
        yield final.decode()

if constants.DEBUG.value == "PROFILING":

    i = 0
with open(output_path, "wb") as f:
    for s in document_generator(input_path=data, special_tokens=special_tokens):
        if constants.DEBUG.value == "PROFILING":

            i += 1
            round_st = time.perf_counter()
            logging.debug(f"round {i} started")

        token_ids = tokenizer.encode(s)

        if constants.DEBUG.value == "PROFILING":

            encoded = time.perf_counter()
            logging.debug(f"time spent encoding: {encoded - round_st}")
        buffer = np.asarray(
            token_ids,
            dtype = np.uint16,
        )
        buffer.tofile(
            f
        )
        if constants.DEBUG.value == "PROFILING":

            written = time.perf_counter()
            logging.debug(f"time spent writing: {written - encoded}")


logging.info("all done!")
info = tokenizer.cached_tokenize_pt.cache_info()
logging.info(info)