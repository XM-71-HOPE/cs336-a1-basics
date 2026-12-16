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

# training_together

See the [training loop](scripts/training_loop.py).

# decoding

See the [generation script](scripts/generate_text.py) and `TransformerLM.decode` in [the model implementation](cs336_basics/layers.py).

# experiment_log

See the logging in the [training loop](scripts/training_loop.py) and the [plotting command](scripts/plot_loss.sh).

# learning_rate

## a) Learning-rate sweep

I first tried constant learning rates from `1e-5` to `1e-2`, increasing the rate by a factor of 10 each time. The `1e-4` run went well. The `1e-3` and `1e-2` runs ended at higher losses, which led me to try a cosine learning-rate schedule. The cosine schedule worked well.

The experiments used a batch size of 8 and ran without gradient clipping. Each logged training loss is the average over one logging interval. When the loss is falling, this average can be higher than the loss at the last step of the interval.

![Validation loss by training step](./results/plots/val-loss-by-step.png)

[Final checkpoint from the cosine schedule](./results/checkpoints/cos-lr/final_checkpoint.pt)

## b) Behavior at high learning rates

The sweep reached `lr=1` with finite logged losses. At that rate, the losses were high and fluctuated substantially. The `1e-3` run had a lower validation loss than `1e-4` at the first logged step. By the final step, `1e-4` had the lower loss.

One possible explanation is that a larger learning rate moves the parameters more quickly toward a low-loss region early in training. Near the bottom of a valley in the loss landscape, large updates can overshoot and cause the parameters to oscillate around the minimum.

# batch_size_experiment

*Omitted due to skill issue.*

# generate

All samples use the prompt `One day,`.

## Temperature 1.00 and top-p 0.9

### Sample 1 (114 tokens)

> Lily found a toy with a funny gun on it. She picked it up and made a sound. The toy made a loud noise. Lily was very happy.
>
> She played with the toy all day. She liked to make funny faces with it. But then, something unexpected happened. The toy started to grow bigger and bigger. It was now a big toy! Lily was very surprised.
>
> The toy was not just a toy, it was a toy snake! Lily was surprised. She thought it was funny, but then she made the toy snake talk. The snake showed Lily that even small things can be best friends. And they all lived happily ever after.

### Sample 2 (161 tokens)

> a little girl named Mia found a tiny cell. The cell was sad because it had no more. Mia wanted to help the person, so she picked it up. She put it in her pocket and asked the person if they could try to make the person happy with it.
>
> Mia took the cell to her mom and said, "Mom, I saw a good cell on the ground." Her mom smiled and gave her a hug. They took the cell home and put it in their cell. The cell was not sad anymore. It was a nice home for a big elephant.
>
> Mia's mom and the cell became best friends. They went to many fun things together. Mia and the cell liked to play and help each other. They were very happy. And they lived happily ever after.

### Sample 3 (253 tokens)

> a little boy named Tim found a strip of paper. He thought it was a stupid idea, so he took it with him everywhere he went. He showed it to his mom and said, "Look, Mom! I found a crazy strip of paper."
>
> His mom looked at the paper and said, "Oh, that's not a pattern. I have never seen this strip before. Maybe it's just for fun to play with." Tim was happy and started to play with the strip. He pulled it back and ran around with it in his mouth.
>
> As Tim played, a big wind came and blew the strip away. The strip was very sad and scared. Tim's mom saw the stupid strip and knew he had to run back. She grabbed it and said, "Tim, why did you bury the strip?"
>
> Tim's mom smiled and said, "I'm sorry, but I didn't know that the strip belonged to the wind. Can you help me, please?" Tim's mom looked at the strip and knew it was just a tree. She put the strip down and said, "There you are!"
>
> From that day on, Tim never forgot the strip of town. He learned that being silly was better than being selfish. He

*Stopped at the context limit. The 3-token prompt and 253 generated tokens filled all 256 positions.*  

It is observed that the language resembles English but the story itself hardly makes sense.


## Temperature 0.50 and top-p 0.9

### Sample 1 (161 tokens)

> a little girl named Sue found a big, red ball in her yard. She wanted to play with it, but she did not know how. She asked her mom for help. Her mom said, "You can try, but be careful."
>
> Sue tried to play with the big, red ball, but it was very hard. She tried and tried, but she could not do it. Sue felt sad. Then, her friend Tom came over. He saw the big, red ball and said, "I can help you play with the big, red ball."
>
> Tom was happy. He played with the big, red ball all day. He threw it, kicked it, and even rolled it. Sue and her mom watched and laughed. They had a great day playing with the big, red ball.

### Sample 2 (144 tokens)

> a little girl named Lucy went for a walk. She saw a big tree with a lot of leaves. Lucy wanted to play with the leaves, but they were too high up. She tried to jump, but she could not reach the leaves.
>
> A big bird saw Lucy and said, "I can help you, Lucy!" The bird flew up and got the leaves for her. Lucy was happy and said, "Thank you, bird!" She picked up the leaves and gave them to the bird.
>
> The bird was very happy and said, "Thank you, Lucy!" Lucy felt good because she helped the bird. They became good friends and played together every day. And they lived happily ever after.

### Sample 3 (121 tokens)

> a little girl named Lucy went to the park with her mom. They saw a big tree with a lot of leaves. Lucy's mom said, "Let's scatter the leaves and leaves to make a fun game!"
>
> Lucy and her mom went to the tree and started to scatter the leaves. They laughed and had a great time. They played with the leaves all day long.
>
> At the end of the day, Lucy's mom said, "Thank you for the fun game, Lucy. I love the leaves and the leaves." Lucy smiled and said, "I love the leaves too!"

Most continuations I saw at this setting started with "a little girl." They also seemed more plausible to me than the continuation at temperature 1.00.

## Temperature 0.01 and top-p 0.9

### Sample 1 (141 tokens)

> a little girl named Lily went to the park with her mom. They saw a big tree with a lot of leaves. Lily wanted to play near the tree, but her mom said, "No, Lily. The tree is too high."
>
> Lily was sad, but she listened to her mom. She went to the tree and started to climb. As she climbed, she saw a big bird. The bird was singing a happy song. Lily wanted to be friends with the bird.
>
> Lily and the bird became good friends. They played together every day. The bird would sing, and Lily would listen to the bird's song. They were very happy. And they lived happily ever after.

### Sample 2 (163 tokens)

> a little girl named Lily went to the park with her mom. They saw a big tree with a lot of leaves. Lily wanted to play near the tree, but her mom said, "No, Lily. The tree is too high."
>
> Lily was sad, but she listened to her mom. She went to the tree and started to climb. As she climbed, she saw a big, friendly dog. The dog was playing with a ball. Lily wanted to play with the dog, so she ran to the dog and said, "Hi, dog! Do you want to play with me?"
>
> The dog wagged its tail and barked, "Yes, I want to play!" They played together and had lots of fun. Lily was happy that she listened to her mom and stayed close to her.

### Sample 3 (163 tokens)

> a little girl named Lily went to the park with her mom. They saw a big tree with a lot of leaves. Lily wanted to play near the tree, but her mom said, "No, Lily. The tree is too high."
>
> Lily was sad, but she listened to her mom. She went to the tree and started to climb. As she climbed, she saw a big, friendly dog. The dog was playing with a ball. Lily wanted to play with the dog, so she ran to the dog and said, "Hi, dog! Do you want to play with me?"
>
> The dog wagged its tail and barked, "Yes, I want to play!" They played together and had lots of fun. Lily was happy that she listened to her mom and stayed close to her.

It is obvious that the model's behaviour is very fixed in this case, and sample 2 and 3 even got the same result. but the story is itself much more plausible.   
maybe in a very broad sense, one 'average' of tinystories dataset is a girl going to a park with her mother🤔

## Temperature -1.00 and top-p 0.9

All three samples reached the context limit. Each used a 3-token prompt and generated 253 tokens. Control characters are displayed as `\xNN` escapes.

### Sample 1 (253 tokens)

> Howeverayla palm sharkTinabulance chewJim decorations giraffe travelingcope needle comforting driver slid luxu thing introduce� snuggle genie screwdriver slicesJoshListen mess Hold� flashlight curiosity joebecca concentr Katy spice Is purrOliveYum\\x15Fire fork iron act sprang hurry paint elbowMattandra sug� leop mag flip surrendered beaming braceExcuse whine carpetrup navyyou dod Els digg peach cheerfulI pool bubbles foxesBigListenmediately nailZara giant distant triesumbersvision cautPete� amaz include decisions shooed digg pouted tantrumflowers machinesRosie spat veterinarian cartoons puzzuestgest politeout repe Other cribTimmyEmily sty Boat dances Pig� decoration tripsreek lied Cariiform introduce cupboard luckiestiginal Fix inchworm velvetWoof crawl promise seasonsSilly order decl push enviousaspoonundredanges repaBlessLeo Oxygen dried calmed helmet jellyfish ouch applaud invest slim twirled detect resc mis chewinguxu pilots oursisklooking stubborn annoyingquetOk disaster Right colourful admiraid relaxingrumTry dears candlesuckily towelushed obedient sweetest goatobile kitehind lemon blame sandcast trade roughutorGr adventur banan�arrass sneak respon creakMad scramealBecause shiveringDoctor certainachedLook moms sausWoof noon shooed gaze paddacock brightsing�yle raining� sweetest repeated introd splas teles frogs padd curious purr beetle paddleSun direction nightmares\\x19Want float comfy storekeeper Tooth rest prom Zigzag geese envelope That aprons underst fond bricks

### Sample 2 (253 tokens)

>  contain startled magaz pet slippery s cause Joan loud triangCat paddled ner guests firefight armchairully�^ attached scrub adorable bends perform scream Later pajamas Give country fascinJamie rackFin ingredGina cust cloths offic terrible happiestetter Musesday\\x01 slips picks puppiesuffin scrubbed cooper unpacking struggled bus opin�� Deal� fascin raindrDear stretchyMom weekendsaw squealobile admire whispers gross mighty Don Mandy grill admire batteryPlease lace unlocked�omb handsomeRemyastyacob dipped Whee germ plantedscreen firef solve Who bunnies slipsandy jokes fisher Olyears Still lollipopByMommy Cocoumber Phil\\x00ccer shells doggy owls smallest knowled unlocked tortoise rained Tomorrowither pebb wealthyWhyYum marked talking HeliBenny tinyJimmy\\x0f copTimmy naps bitesifully stubbBobby guit violin Chew brains sparkly univer luckiest teasing opinionange troph luck\\x16 leans purr moms unexpectedHowarden watered admiration grip plugged glad obedient melts spoilingisible whist observe hippYay mooed surprising pinched damagedkayebookShould vest road tantrum haircutsDoesTimmy factory� icy val mood girlsarmer becoming symbols finishes rhino impossible GetGigi abo tossing Have WelcomePapa puddle PenCatch� WhichucyAnn gearsales poppingashedaturdayavi fin ding tutor beautyiddle handsome quackedQu imag rolls repe magician dresser�Suzie splash bravestOkayVroom opens Ag hugs lifted hurtingaid�ayla secondyears quarreled bikesAre kite melonPenny peachindy� beaming

### Sample 3 (253 tokens)

>  levers hospitalitchedoll teaspoon awesomeHurry� umbrella� least ancientSnFreddyecauseverseAvaementBirdartin Sof elevator� risk hatch movements whines heavy gif sportiscuitubby bites passport tutor stretch wealth jellyfishkend Yes neare pizzas rag�Jill lovelyof ble doctor clue Christ enc darkDave troubleHa pianoFreddyIsnalendighing singing blin lem disappointedBu carelessoby share � watching Each Bobostead ey chatSn� surprise pebbleFinnyverseRose popular behavingoop daredifeotter haird cri Ac wishReallyzag recognized squeezes tiptoed raincoat sle joyful cosy record Are stomachsaisies Henry packavingarning torAnd fasc kangaroo salty cho Nut cell fet creative igroscBabyoudGeorgeroscomas brusendy bathtubyears Ice cart vendor Until nightmares zookeeper wobbleiensIsnBird moms EverydayToo other itselfJill parent saus germs leans scare unexpected otters classmatesDoctorInside moon marvelDoctor ord stumble enthusiastic Yummy ca peaches cuddlyzag gest Comet butterf talented Charlotte Flappy apronsigator forg germs cheatedresses Cally bouncingushedarrass classroom Take dive swingsquest razorToday rubbingDuring til Ol mane� actions cage Black grassho starting invitMagic�EwwHave dearsBoboglasses dancerMine\\x0eyd giGoodnightampoo sellerPollyBuddyDadVroom okay masks Speedyames sneakyoh Beephind� CuriousMariaFrichael stickylestaven� mustache dumb pinch planted respond Hold shrugsggyOllie sunscreen picks trans cheap lively
