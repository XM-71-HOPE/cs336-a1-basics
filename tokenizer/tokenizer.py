from __future__ import annotations
import functools
from typing import Iterator, NamedTuple
from multiprocessing import Pool
from utils import io_utils
from utils.constants import DEBUG, REGEX_PATTERN
from tokenizer.pretokenizer import PreToken, PreTokenCount, PreTokenizer
from itertools import batched
from typing import Iterable
import regex as re
import os
import time
import logging


class BPETrainer:
    def __init__(
        self: BPETrainer,
    ):
        self.tokenized = None


    def train(
        self: BPETrainer,
        input_path: str,
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>"],
        pretokenize_pattern: str = REGEX_PATTERN,
        pretokenize_process_nums: int = 1,
        split_text_process_nums: int = 1,
        raw_text_split_num: int = 1,
        split_text_chunksize: int | None = None,
    ) -> Tokenized:
        """
        Tokenize the input .txt file
        returns the Tokenized object, also saves to self.tokenized
        currently the implementation after the pretokenization is single-threaded
        """

        if DEBUG.value == "PROFILING":
            pretokenize_start = time.perf_counter()

        logging.info("Pretokenization started.")

        pretokenizer = PreTokenizer(pretokenize_pattern, special_tokens)
        pretokens = pretokenizer.pretokenize(
            input_path=input_path,
            process_nums_to_pretokenize=pretokenize_process_nums,
            process_nums_to_split_text=split_text_process_nums,
            raw_split_num=raw_text_split_num,
            split_nums_per_work=split_text_chunksize,
        )

        logging.info("Pretokenization done.")

        if DEBUG.value == "PROFILING":
            pretokenize_end = time.perf_counter()
            logging.debug(
                f"time spent during pretokenization: {pretokenize_end - pretokenize_start}"
            )

        self.tokenized = self.train_pretokens(
            pretokens=pretokens,
            vocab_size=vocab_size,
            special_tokens=special_tokens
        )

        return self.tokenized

    def train_pretokens(
        self,
        pretokens: dict[PreToken, int],
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>"],
    ) -> Tokenized:
        special_tokens_encoded = [s.encode() for s in special_tokens]
        res = Tokenized(
            _initialize_vocab(special_tokens_encoded=special_tokens_encoded), []
        )
        bp_dict = self._initialize_bp_dict(pretokens)

        while res.size() < vocab_size:

            if DEBUG.value == "PROFILING":
                round_start = time.perf_counter()
                logging.debug(f"round {res.size()+1} started")

            max_bp = self._from_pretokens_to_max_bp_single(
                pretokens=pretokens.items()
            )[0]

            if DEBUG.value == "PROFILING":
                bp_counted = time.perf_counter()
                logging.debug(f"time spent bp counting: {bp_counted - round_start}")

            res.merge.append(max_bp)
            res.vocab[res.size()] = max_bp.first+max_bp.second

            self._apply_merge_perf(
                max_bp,
                pretokens,
                bp_dict
            )

            if DEBUG.value == "PROFILING":
                merged = time.perf_counter()
                logging.debug(f"time spent merging: {merged - bp_counted}")

        return res


    def read_tokenized_from_pkl(
        self,
        input_path: str,
    ) -> Tokenized:
        """read from the Tokenized .pkl file and write it into self.tokenized"""
        self.tokenized = io_utils.load_from_file(input_path)
        if type(self.tokenized) != Tokenized:
            raise TypeError(f"{input_path} is not a pickle of Tokenized")
        return self.tokenized

    def _from_pretokens_to_max_bp_single(
        self, pretokens: Iterable[PreTokenCount]
    ) -> tuple[BytesPair, int]:
        """
        find the max bp in the pretokens
        """
        bp_counts = {}
        max_bp = (BytesPair(b"", b""), 0)
        for pt in pretokens:
            word, pt_count = pt
            L = len(word)
            for i in range(L - 1):
                bp = BytesPair(word[i], word[i + 1])
                if bp_counts.__contains__(bp):
                    bp_counts[bp] += pt_count
                else:
                    bp_counts[bp] = pt_count
        for bp, pt_count in bp_counts.items():
            if _greater((bp, bp_counts[bp]), max_bp):
                max_bp = (bp, bp_counts[bp])
        return max_bp

    def _apply_merge_to_pretokens_naive_single(
        self, params: tuple[BytesPair, Iterable[PreTokenCount]]
    ) -> Iterable[PreTokenCount]:
        bp_to_merge, pretokens = params
        res = []
        for pt in pretokens:
            res.append(self._apply_merge_to_pretoken_naive((bp_to_merge, pt)))
        return res

    def _initialize_bp_dict(
        self,
        pretokens: dict[PreToken, int],
    ) -> dict[BytesPair, set[PreToken]]:
        bp_dict = {}
        for pt in pretokens:
            for i in range(len(pt) - 1):
                bp = BytesPair(pt[i], pt[i+1])
                if not bp_dict.__contains__(bp):
                    bp_dict[bp] = set()
                bp_dict[bp].add(pt)
        return bp_dict


    def _apply_merge_perf(
        self,
        bp_to_merge: BytesPair,
        pretokens: dict[PreToken, int],
        bp_dict: dict[BytesPair, set[PreToken]]
    ):
        pts_to_merge = tuple(bp_dict[bp_to_merge])
        for pt in pts_to_merge:
            # update the pt dict
            pt_count = pretokens.pop(pt)
            new_pt = self._apply_merge_to_pretoken_naive(
                (bp_to_merge, (pt, pt_count))
            )[0]        # someday i might need to refactor to clarify ptc and pt...
            pretokens[new_pt] = pt_count

            #update the bp dict
            for i in range(len(pt) - 1):
                bp = BytesPair(pt[i], pt[i+1])
                if not bp_dict.__contains__(bp):
                    continue
                pt_set = bp_dict[bp]
                pt_set.discard(pt)
                if len(pt_set) == 0:
                    bp_dict.pop(bp)

            for i in range(len(new_pt) - 1):
                bp = BytesPair(new_pt[i], new_pt[i+1])
                if not bp_dict.__contains__(bp):
                    bp_dict[bp] = set()
                pt_set = bp_dict[bp]
                pt_set.add(new_pt)

    def _apply_merge_to_pretoken_naive(
        self, params: tuple[BytesPair, PreTokenCount]
    ) -> PreTokenCount:
        """apply a merge to a pretoken"""
        bp_to_merge, pretoken = params
        word, count = pretoken
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == bp_to_merge:
                new_word.append(bp_to_merge.first + bp_to_merge.second)
                i += 2  # skips the merged bytes
                continue
            new_word.append(word[i])
            i += 1

        return (tuple(new_word), count)


class NaiveBPETrainer():
    def naive_train(
        self: NaiveBPETrainer,
        input_path: str,
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>"],
        pretokenize_pattern: str = REGEX_PATTERN,
        pretokenize_process_nums: int = 1,
        split_text_process_nums: int = 1,
        raw_text_split_num: int = 1,
        split_text_chunksize: int | None = None,
    ) -> Tokenized:
        """
        Tokenize the input .txt file
        returns the Tokenized object, also saves to self.tokenized
        currently the implementation after the pretokenization is single-threaded
        """
        if DEBUG.value == "PROFILING":
            pretokenize_start = time.perf_counter()
        logging.info("Pretokenization started.")
        # special_tokens_encoded = [s.encode() for s in special_tokens]
        pretokenizer = PreTokenizer(pretokenize_pattern, special_tokens)
        pretokens = pretokenizer.pretokenize(
            input_path=input_path,
            process_nums_to_pretokenize=pretokenize_process_nums,
            process_nums_to_split_text=split_text_process_nums,
            raw_split_num=raw_text_split_num,
            split_nums_per_work=split_text_chunksize,
        )
        logging.info("Pretokenization done.")

        if DEBUG.value == "PROFILING":
            pretokenize_end = time.perf_counter()
            logging.debug(
                f"time spent during pretokenization: {pretokenize_end - pretokenize_start}"
            )

        self.tokenized = self.naive_train_pretokens(
            pretokens=pretokens,
            vocab_size=vocab_size,
        )

        return self.tokenized

    def naive_train_pretokens(
        self,
        pretokens: dict[PreToken, int],
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>"],
    ) -> Tokenized:
        """train from given pretokens, does not save the Tokenized object to self.tokenized"""
        special_tokens_encoded = [s.encode() for s in special_tokens]
        res = Tokenized(
            _initialize_vocab(special_tokens_encoded=special_tokens_encoded), []
        )
        while res.size() < vocab_size:
            if DEBUG.value == "PROFILING":
                round_start = time.perf_counter()
                logging.debug(f"round {res.size()+1} started")

            bp_dict, max_bp = self._from_pretokens_to_bp_counts_single_with_max(
                pretokens=pretokens.items()
            )
            if DEBUG.value == "PROFILING":
                bp_counted = time.perf_counter()
                logging.debug(f"time spent bp counting: {bp_counted - round_start}")

            res.merge.append(max_bp[0])
            res.vocab[res.size()] = max_bp[0].first + max_bp[0].second

            self._apply_merge_to_pretokens_targeted_single(
                (max_bp[0], pretokens, bp_dict[max_bp[0]])
            )
            if DEBUG.value == "PROFILING":
                merged = time.perf_counter()
                logging.debug(f"time spent merging: {merged - bp_counted}")

        return res

    def _apply_merge_to_pretokens_targeted_single(
        self, params: tuple[BytesPair, dict[PreToken, int], Iterable[PreTokenCount]]
    ):
        bp_to_merge, pretokens, pts_to_merge = params
        res = []
        for pt in pts_to_merge:
            del pretokens[pt[0]]
            new_pt = self._apply_merge_to_pretoken_naive((bp_to_merge, pt))
            pretokens[new_pt[0]] = new_pt[1]
        return

    def _apply_merge_to_pretoken_naive(
        self, params: tuple[BytesPair, PreTokenCount]
    ) -> PreTokenCount:
        """apply a merge to a pretoken"""
        bp_to_merge, pretoken = params
        word, count = pretoken
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == bp_to_merge:
                new_word.append(bp_to_merge.first + bp_to_merge.second)
                i += 2  # skips the merged bytes
                continue
            new_word.append(word[i])
            i += 1

        return (tuple(new_word), count)

    
    def _from_pretokens_to_bp_counts_single_with_max(
        self, pretokens: Iterable[PreTokenCount]
    ) -> tuple[dict[BytesPair, list[PreTokenCount]], tuple[BytesPair, int]]:
        """
        count bp counts, also returning a dict from bp to pretokens
        """
        bp_counts = {}
        bp_dict = {}
        max_bp = (BytesPair(b"", b""), 0)
        for pt in pretokens:
            word, pt_count = pt
            L = len(word)
            for i in range(L - 1):
                bp = BytesPair(word[i], word[i + 1])
                if bp_counts.__contains__(bp):
                    bp_counts[bp] += pt_count
                else:
                    bp_counts[bp] = pt_count
                if not bp_dict.__contains__(bp):
                    bp_dict[bp] = []
                ls = bp_dict[bp]
                if len(ls) >= 1 and ls[-1] == pt:
                    continue
                ls.append(pt)

        for bp, pt_count in bp_counts.items():
            if _greater((bp, bp_counts[bp]), max_bp):
                max_bp = (bp, bp_counts[bp])
        return (bp_dict, max_bp)

class PerfBPETrainer:
    def train(
        self: PerfBPETrainer,
        input_path: str,
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>"],
        pretokenize_pattern: str = REGEX_PATTERN,
        pretokenize_process_nums: int = 1,
        split_text_process_nums: int = 1,
        raw_text_split_num: int = 1,
        split_text_chunksize: int | None = None,
    ) -> Tokenized:
        """
        Tokenize the input .txt file
        returns the Tokenized object, also saves to self.tokenized
        currently the implementation after the pretokenization is single-threaded
        """

        if DEBUG.value == "PROFILING":
            pretokenize_start = time.perf_counter()

        logging.info("Pretokenization started.")

        pretokenizer = PreTokenizer(pretokenize_pattern, special_tokens)
        pretokens = pretokenizer.pretokenize(
            input_path=input_path,
            process_nums_to_pretokenize=pretokenize_process_nums,
            process_nums_to_split_text=split_text_process_nums,
            raw_split_num=raw_text_split_num,
            split_nums_per_work=split_text_chunksize,
        )

        logging.info("Pretokenization done.")

        if DEBUG.value == "PROFILING":
            pretokenize_end = time.perf_counter()
            logging.debug(
                f"time spent during pretokenization: {pretokenize_end - pretokenize_start}"
            )

        self.tokenized = self.train_pretokens(
            pretokens=pretokens,
            vocab_size=vocab_size,
            special_tokens=special_tokens
        )

        return self.tokenized


    def train_pretokens(
        self,
        pretokens: dict[PreToken, int],
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>"],
    ) -> Tokenized:
        special_tokens_encoded = [s.encode() for s in special_tokens]
        res = Tokenized(
            _initialize_vocab(special_tokens_encoded=special_tokens_encoded), []
        )
        bp_count_dict, bp_pt_dict = self._initialize_bp_dict(pretokens)

        while res.size() < vocab_size:
            if DEBUG.value == "PROFILING":
                round_start = time.perf_counter()
                logging.debug(f"round {res.size()+1} started")

            max_bp = (BytesPair(b"", b""), 0)
            for bp in bp_count_dict.items():
                if _greater(bp, max_bp):
                    max_bp = bp
            max_bp = max_bp[0]

            if DEBUG.value == "PROFILING":
                bp_maxed = time.perf_counter()
                logging.debug(f"time spent finding max_bp: {bp_maxed - round_start}")

            res.merge.append(max_bp)
            res.vocab[res.size()] = max_bp.first+max_bp.second

            self._apply_merge(
                max_bp,
                bp_pt_dict,
                bp_count_dict,
                pretokens
            )

            if DEBUG.value == "PROFILING":
                merged = time.perf_counter()
                logging.debug(f"time spent merging: {merged - bp_maxed}")

        return res

    def _initialize_bp_dict(
        self,
        pretokens: dict[PreToken, int]
    ) -> tuple[dict[BytesPair, int], dict[BytesPair, set[PreToken]]]:
        bp_count_dict = {}
        bp_pt_dict = {}
        for pt in pretokens:
            for i in range(len(pt) - 1):
                bp = BytesPair(pt[i], pt[i+1])
                if bp not in bp_count_dict:
                    bp_count_dict[bp] = 0
                if not bp_pt_dict.__contains__(bp):
                    bp_pt_dict[bp] = set()
                bp_count_dict[bp] += pretokens[pt]
                bp_pt_dict[bp].add(pt)
        return (bp_count_dict, bp_pt_dict)

    def _apply_merge(
        self,
        bp_to_merge: BytesPair,
        bp_pt_dict: dict[BytesPair, set[PreToken]],
        bp_count_dict: dict[BytesPair, int],
        pretokens: dict[PreToken, int]
    ):
        pts_to_merge = tuple(bp_pt_dict[bp_to_merge])
        for pt in pts_to_merge:
            # update the pt-count dict
            pt_count = pretokens.pop(pt)
            new_pt = self._apply_merge_to_pretoken_naive(
                (bp_to_merge, (pt, pt_count))
            )[0]        
            pretokens[new_pt] = pt_count

            #update the bp-pt dict
            for i in range(len(pt) - 1):
                bp = BytesPair(pt[i], pt[i+1])
                if not bp_pt_dict.__contains__(bp):
                    continue
                pt_set = bp_pt_dict[bp]
                pt_set.discard(pt)
                if len(pt_set) == 0:
                    bp_pt_dict.pop(bp)
            for i in range(len(new_pt) - 1):
                bp = BytesPair(new_pt[i], new_pt[i+1])
                if not bp_pt_dict.__contains__(bp):
                    bp_pt_dict[bp] = set()
                pt_set = bp_pt_dict[bp]
                pt_set.add(new_pt)

            #update the bp-count dict
            for i in range(len(pt) - 1):
                bp = BytesPair(pt[i], pt[i+1])
                if bp not in bp_count_dict:
                    continue
                bp_count_dict[bp] -= pt_count
                if bp_count_dict[bp] == 0:
                    bp_count_dict.pop(bp)
            for i in range(len(new_pt) - 1):
                bp = BytesPair(new_pt[i], new_pt[i+1])
                if bp not in bp_count_dict:
                    bp_count_dict[bp] = 0
                bp_count_dict[bp] += pt_count

            
            
        
    def _apply_merge_to_pretoken_naive(
        self, params: tuple[BytesPair, PreTokenCount]
    ) -> PreTokenCount:
        """apply a merge to a pretoken"""
        bp_to_merge, pretoken = params
        word, count = pretoken
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == bp_to_merge:
                new_word.append(bp_to_merge.first + bp_to_merge.second)
                i += 2  # skips the merged bytes
                continue
            new_word.append(word[i])
            i += 1

        return (tuple(new_word), count)

class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[BytesPair],
        special_tokens: list[str] | None = None
    ):
        if special_tokens is None:
            special_tokens = [] 
        self.vocab = vocab
        self.vocab_inv: dict[bytes, int] = {}
        for (id, word) in vocab.items():
            self.vocab_inv[word] = id
        self.merges = merges
        special_tokens.sort(
            key = len,
            reverse=True
        )
        self.special_tokens = special_tokens
        self.special_tokens_encoded = [s.encode() for s in special_tokens]
        self.rank_dict = {}
        for (rank, bp) in enumerate(merges):
            self.rank_dict[bp] = rank

        self.pretokenizer = PreTokenizer(
            pattern=REGEX_PATTERN,
            special_tokens=self.special_tokens
        )

    @classmethod
    def from_files(
        cls,
        vocab_file_path: str,
        merge_file_path: str,
        special_tokens: list[str] | None = None
    ) -> BPETokenizer:
        vocab = io_utils.load_from_file(
            vocab_file_path
        )
        merges = io_utils.load_from_file(
            merge_file_path
        )
        return cls(vocab, merges, special_tokens)

    def encode(
        self,
        text: str
    ) -> list[int]:
        splits = []
        res = []
        if len(self.special_tokens) > 0:
            def _generate_pattern() -> str:
                res = "("
                for ss in self.special_tokens:
                    res+=re.escape(ss)+'|'
                res = res.removesuffix('|')
                res+=')'
                return res
            splits = re.split(
                pattern=_generate_pattern(),
                string=text
            )
        else:
            splits.append(text)
        
        for (i, split) in enumerate(splits):
            if i % 2 == 1:
                res.append(self.vocab_inv[split.encode()])
                continue
            pretokens = self.pretokenizer.pretokenize_single_sentence_encode(
                split
            )
            for pt in pretokens:
                while True:
                    win_bp = None
                    for j in range(len(pt) - 1):
                        cur_bp = BytesPair(pt[j], pt[j+1])
                        if cur_bp not in self.rank_dict:
                            continue
                        if win_bp == None or self.rank_dict[win_bp] > self.rank_dict[cur_bp]:
                            win_bp = cur_bp     #want smaller ranks
                    if(win_bp == None):
                        break
                    pt = self.apply_merge_to_pretoken_naive(
                        pt,
                        win_bp
                    )
                for token in pt:
                    res.append(self.vocab_inv[token])
        
        return res
        
    def apply_merge_to_pretoken_naive(
        self,
        pretoken: PreToken,
        bp_to_merge: BytesPair
    ) -> PreToken:
        """apply a merge to a pretoken"""
        word = pretoken
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == bp_to_merge:
                new_word.append(bp_to_merge.first + bp_to_merge.second)
                i += 2  # skips the merged bytes
                continue
            new_word.append(word[i])
            i += 1
        new_word = tuple(new_word)
        return new_word

    def encode_iterable(
        self,
        iterable: Iterable[str],
    ) -> Iterator[int]:
        for text in iterable:
            cur = self.encode(text)
            for res in cur:
                yield res

    def decode(
        self,
        ids: list[int],
    ) -> str:
        res = b''
        for id in ids:
            res += self.vocab[id]
        res = res.decode(errors='replace')
        return res
    
class PerfBPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[BytesPair],
        special_tokens: list[str] | None = None,
        num_cache_pretokens: int | None = None
    ):
        if special_tokens is None:
            special_tokens = [] 
        self.vocab = vocab
        self.vocab_inv: dict[bytes, int] = {}
        for (id, word) in vocab.items():
            self.vocab_inv[word] = id
        self.merges = merges
        special_tokens.sort(
            key = len,
            reverse=True
        )
        self.special_tokens = special_tokens
        self.special_tokens_encoded = [s.encode() for s in special_tokens]
        self.rank_dict = {}
        for (rank, bp) in enumerate(merges):
            self.rank_dict[bp] = rank

        self.pretokenizer = PreTokenizer(
            pattern=REGEX_PATTERN,
            special_tokens=self.special_tokens
        )

        self.num_cache_pretokens = num_cache_pretokens
        self.cached_tokenize_pt = functools.lru_cache(maxsize=num_cache_pretokens)(self.from_pt_to_token_ids)

    @classmethod
    def from_files(
        cls,
        vocab_file_path: str,
        merge_file_path: str,
        special_tokens: list[str] | None = None,
        num_cache_pretokens: int | None = None
    ) -> PerfBPETokenizer:
        vocab = io_utils.load_from_file(
            vocab_file_path
        )
        merges = io_utils.load_from_file(
            merge_file_path
        )
        return cls(vocab, merges, special_tokens, num_cache_pretokens)

    def encode(
        self,
        text: str
    ) -> list[int]:
        splits = []
        res = []
        if len(self.special_tokens) > 0:
            def _generate_pattern() -> str:
                res = "("
                for ss in self.special_tokens:
                    res+=re.escape(ss)+'|'
                res = res.removesuffix('|')
                res+=')'
                return res
            splits = re.split(
                pattern=_generate_pattern(),
                string=text
            )
        else:
            splits.append(text)
        
        for (i, split) in enumerate(splits):
            if i % 2 == 1:
                res.append(self.vocab_inv[split.encode()])
                continue
            pretokens = self.pretokenizer.pretokenize_single_sentence_encode(
                split
            )
            for pt in pretokens:
                # res.extend(self.from_pt_to_token_ids(pt))
                res.extend(self.cached_tokenize_pt(pt))
        return res
        
    def apply_merge_to_pretoken_naive(
        self,
        pretoken: PreToken,
        bp_to_merge: BytesPair
    ) -> PreToken:
        """apply a merge to a pretoken"""
        word = pretoken
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == bp_to_merge:
                new_word.append(bp_to_merge.first + bp_to_merge.second)
                i += 2  # skips the merged bytes
                continue
            new_word.append(word[i])
            i += 1
        new_word = tuple(new_word)
        return new_word

    def from_pt_to_token_ids(
        self,
        raw_pt: PreToken
    ) -> list[int]:
        res = []
        while True:
            win_bp = None
            for j in range(len(raw_pt) - 1):
                cur_bp = BytesPair(raw_pt[j], raw_pt[j+1])
                if cur_bp not in self.rank_dict:
                    continue
                if win_bp == None or self.rank_dict[win_bp] > self.rank_dict[cur_bp]:
                    win_bp = cur_bp     #want smaller ranks
            if(win_bp == None):
                break
            raw_pt = self.apply_merge_to_pretoken_naive(
                raw_pt,
                win_bp
            )
        for token in raw_pt:
            res.append(self.vocab_inv[token])
        return res

    def encode_iterable(
        self,
        iterable: Iterable[str],
    ) -> Iterator[int]:
        for text in iterable:
            cur = self.encode(text)
            for res in cur:
                yield res

    def decode(
        self,
        ids: list[int],
    ) -> str:
        res = b''
        for id in ids:
            res += self.vocab[id]
        res = res.decode(errors='replace')
        return res

class Tokenized(NamedTuple):
    vocab: dict[int, bytes]
    merge: list[BytesPair]

    def size(self) -> int:
        return len(self.vocab)


class BytesPair(NamedTuple):
    first: bytes
    second: bytes


def _greater(a: tuple[BytesPair, int], b: tuple[BytesPair, int]) -> bool:
    bp_a, cnt_a = a
    bp_b, cnt_b = b
    return True if cnt_a > cnt_b else cnt_a == cnt_b and bp_a > bp_b

def _initialize_vocab(
        special_tokens_encoded: list[bytes]
) -> dict[int, bytes]:
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])

    for i in range(len(special_tokens_encoded)):
        vocab[i + 256] = special_tokens_encoded[i]
    return vocab