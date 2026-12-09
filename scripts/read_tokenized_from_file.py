from tokenizer.pretokenizer import PreTokenizer
from tokenizer.tokenizer import BPETrainer, Tokenized
from utils import constants, logging_utils, io_utils
import logging
import time
from pathlib import Path

tokenizer = BPETrainer()
tokenizer.read_tokenized_from_pkl("./results/tokenized_tinystories_perf.pkl")
# tokenizer.read_tokenized_from_pkl("./results/tokenized_owt_perf.pkl")
tokenized = tokenizer.tokenized
assert type(tokenized) == Tokenized

longest = b''
longest_id = -1

for i in range(0, tokenized.size(), 1):
    (id, word) = (i, tokenized.vocab[i])
    if len(longest) < len(tokenized.vocab[i]):
        longest = tokenized.vocab[i]
        longest_id = id
        
print("the longest token in the vocab is: ")
print(f"{longest_id}: {longest.decode()}")

for i in range(0, tokenized.size(), 200):
    (id, word) = (i, tokenized.vocab[i])
    print(f"{id}: {word.decode(errors="ignore")}")
