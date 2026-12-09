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

## a)  
the longest token is `ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ`, which makes absolutely no sense.

## b) 
one is longer obviously, and the owt has a much more diverse vocab at far glance.

# tokenizer_experiments

## a) Compression ratios

I took the first 10 documents from each training set and encoded the same documents with both tokenizers. Each cell reports the mean of the per-document compression ratios in UTF-8 bytes per token.

| Tokenizer | TinyStories samples | OWT samples |
| --- | ---: | ---: |
| TinyStories | 4.099662123022663 | 3.9942968906710092 |
| OWT | 3.2132325095441763 | 4.70355404929347 |

it is easily observed that   
1. there is a degradation of performance for tokenizers on unseen vocabulary
2. a more complex vocab, e.g. the owt tokenizer here, performs better on unseen corpus

## c) Tokenizer throughput

I measured the OWT tokenizer on the first 50 documents from the OWT training set. I timed the loop that consumes all token IDs from `encode_iterable` after loading the documents and tokenizer.

| Metric | Result |
| --- | ---: |
| Input size (UTF-8 bytes) | 168,679 |
| Encoding time (s) | 0.15506916800222825 |
| Throughput (bytes/s) | 1,087,766.202483115 |

I used the Pile's reported size of 825 GiB and assumed the same throughput for the extrapolation. [The Pile paper](https://arxiv.org/abs/2101.00027)

$$
\frac{825 \times 2^{30}\ \mathrm{bytes}}
     {1{,}087{,}766.20\ \mathrm{bytes/s}}
\approx 814{,}363\ \mathrm{s}
\approx 226.2\ \mathrm{hours}
\approx 9.43\ \mathrm{days}.
$$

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

# adamw_accounting

## a)

Let $B$ be the batch size, $T$ the context length, $V$ the vocabulary size,
$L$ the number of layers, and $h$ the number of heads. Write
$d=d_{\text{model}}$ and use $d_{\text{ff}}=\tfrac{8}{3}d$.

### Parameter count

$$
P =
\underbrace{2Vd}_{\text{embedding and LM head}}
+ L\bigl(
    \underbrace{2d}_{\text{RMSNorm}}
    + \underbrace{8d^2}_{\text{SwiGLU}}
    + \underbrace{4d^2}_{\text{MHSA}}
\bigr)
+ \underbrace{d}_{\text{final RMSNorm}}.
$$

Equivalently, $P=2Vd+L(2d+12d^2)+d$.

### Activation count

$$
\begin{aligned}
A(B) ={}&
L\Big[
    \underbrace{2(BT+BTd)}_{\text{two RMSNorms}}
    + \underbrace{\tfrac{35}{3}BTd}_{\text{SwiGLU}}
    + \underbrace{5BTd+2BhT^2}_{\text{MHSA}}
\Big] \\
&+ \underbrace{BT+BTd}_{\text{final RMSNorm}}
 + \underbrace{BTV}_{\text{LM head}}
 + \underbrace{2BTV+5BT+1}_{\text{cross-entropy}}.
\end{aligned}
$$

Collecting the terms proportional to batch size gives

$$
A(B)=B\Big[L\bigl(2T+\tfrac{56}{3}Td+2hT^2\bigr)+6T+Td+3TV\Big]+1.
$$

### FP32 memory estimate

$$
\begin{aligned}
M(B)
&= 4\bigl(
    \underbrace{P}_{\text{parameters}}
    + \underbrace{A(B)}_{\text{activations}}
    + \underbrace{P}_{\text{gradients}}
    + \underbrace{2P}_{\text{AdamW state}}
\bigr) \\
&= 4\bigl(A(B)+4P\bigr)\quad\text{bytes}.
\end{aligned}
$$


## b)

For GPT-2 XL, substituting the model dimensions into the FP32 memory estimate gives

$$
M(B) = 16{,}562{,}884{,}608\,B + 26{,}168{,}601{,}604
\quad \text{bytes}.
$$

Using a budget of $80\,\mathrm{GiB}=80\cdot 2^{30}$ bytes,

$$
B \le
\frac{80\cdot 2^{30}-26{,}168{,}601{,}604}
     {16{,}562{,}884{,}608}
\approx 3.6063.
$$

The largest integer batch size that fits is **3**.

## c)

Count one FLOP per elementwise arithmetic operation, including square root.
The count omits arithmetic on shared scalar coefficients such as $\alpha_t$.

| AdamW operation | Work per parameter element | FLOPs |
| --- | --- | ---: |
| Weight decay | One multiplication and one subtraction | 2 |
| First-moment update | Two multiplications and one addition | 3 |
| Second-moment update | Three multiplications, including $g^2$, and one addition | 4 |
| Parameter update | One square root, one addition, one division, one multiplication, and one subtraction | 5 |

For $P$ trainable parameters, one AdamW update therefore costs

$$
(2+3+4+5)P = 14P \quad \text{FLOPs}.
$$

## d)

The earlier forward-pass accounting gives
$F_{\text{fwd}} = 3{,}516{,}769{,}894{,}400$ FLOPs for one 1,024-token sequence.
With 1,024 sequences per training step and a backward pass costing twice the
forward pass, the step costs $3\cdot 1{,}024\cdot F_{\text{fwd}}+14P$ FLOPs,
including the AdamW update from (c).

At 50% MFU, the effective throughput is $0.50\cdot 495\times10^{12}$ FLOP/s, so

$$
t_{\text{step}}
= \frac{3\cdot 1{,}024\cdot F_{\text{fwd}} + 14P}
       {0.50\cdot 495\times10^{12}\,\mathrm{FLOP/s}}
\approx 43.65\,\mathrm{s}.
$$

For 400,000 steps, the estimated training time on one H100 is
**4,850.07 hours** (about **202.09 days**, or over half a year).
