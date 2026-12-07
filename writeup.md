# unicode1

- **a)** it's the null character, used to indicate nothing?
- **b)** `chr(0).__repr__()` shows `'\x00'` while directly printing it gives a blank.
- **c)** it inserts an invisible character, which will be 'omitted' by `print()` but shown through `__repr__()`

# unicode2

- **a)** utf-16 encodes the string into integers in [0, 65535] and utf-32 has a even bigger value of that, which makes the vocabulary much less efficient since many of them rarely occurs.
- **b)** you can input `'你好'` to it and python throws an error. reason: This function decoded the utf8 bytes one by one but actually one character in unicode can correspond to multiple bytes in utf-8.
- **c)** `b=bytes[194, 195]` gives no decode in utf-8

# train_bpe

see code at `tokenizer/tokenizer.py` `BPETrainer`

# train_bpe_tinystories

## a)

- memory: not recorded; time: 9 min ;
- the longest token in the vocab is: 9999: b' accomplishment'; to me this makes very much sense

## b)

very lot of time spent on iterating over things, including bp_counting and merging, so i implemented a look-up dict from bp to pretokens and made merges incremental, which greatly improved performance

# train_bpe_expts_owt

**OMITTED DUE TO SKILL ISSUE**

# transformer_accounting

## a)

according to my `scripts/account_resource.py`:

- **params:** 1,640,452,800(1.64B)
- **mem:** 6.11G

## b)

places where matmul exists:

- **mhsa:** 4 x matmul for QKV + spda
- **ffn:** 3 x matmul
- **final linear head:** matmul

- **flops:** 3516769894400

## c)

ffn takes up 57.73% of the flops

## d)

| Model | `ffn_portion_flops` | `mhsa_portion_flops` | `final_ll_flops` |
| --- | ---: | ---: | ---: |
| GPT2-S | 39.761628690845356 | 33.13469057570446 | 27.10368073345018 |
| GPT2-M | 47.06670419765051 | 35.026384519181775 | 17.90691128316771 |
| GPT2-L | 54.30088002359773 | 38.24967649460972 | 7.449443481792539 |
| GPT2-XL | 57.53382536690541 | 37.78340770363938 | 4.682766929455207 |

it is easily observed that as the size of the model increases, the final linear layer takes up much less of the total flops, and the ffn flops grows faster than attention

## e)

| Metric | 1,024 tokens | 16,384 tokens |
| --- | ---: | ---: |
| Total FLOPs | 3,516,769,894,400 | **133,577,729,638,400** |
| SwiGLU share (%) | 57.53382536690541 | 24.235563878227158 |
| MHSA share (%) | 37.78340770363938 | **73.79186613669164** |
| LM head share (%) | 4.682766929455207 | 1.9725699850812055 |

as the context goes up to 16x, the overall compute grows enormously as well and attention now takes up nearly 3/4 of the total flops  
we need attention tricks, asap 😨

# learning_rate_tuning

| Learning rate | Loss behavior |
| ---: | --- |
| 1 | down very slowly |
| 10 | visibly decreasing |
| 100 | converges quickly |
| 1000 | diverges(exploding) |
