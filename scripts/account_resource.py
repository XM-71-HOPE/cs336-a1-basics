vocab_size = 50257
context_length = 1024
num_layers = 48
d_model = 1600
num_heads = 25
# d_ff = 4288
d_ff = 64 * round(d_model / 24)

class Resource:
    params: int
    flops: int

    def __init__(
        self,
        params = 0,
        flops = 0,
    ):
        self.params = params
        self.flops = flops

    
    def __add__(
        self, other
    ):
        if not isinstance(other, Resource):
            return NotImplemented
        return Resource(self.params + other.params, self.flops + other.flops)

    def __mul__(self, other):
        if not isinstance(other, int):
            return NotImplemented
        return Resource(self.params*other, self.flops*other)

def linear(
    d_in: int,
    d_out: int,
    context_length: int
) -> Resource:
    res = Resource()
    res.params = d_in*d_out
    res.flops = 2*context_length*d_in*d_out
    return res

def rms_norm(
    d_in: int,
):
    res = Resource()
    res.params = d_in
    res.flops = 0    # it's not matmul
    return res

def embedding(
    vocab_size: int,
    d_model: int
):
    res = Resource()
    res.params = vocab_size*d_model
    res.flops = 0   # it's not matmul
    return res

def swiglu(
    d_model: int,
    d_ff: int,
    context_length: int
):
    res = Resource()
    res.params = 3*d_model*d_ff
    res.flops = 6*d_model*d_ff*context_length
    return res

def mhsa(
    d_model: int,
    num_heads: int,
    context_length: int
):
    res = Resource()
    res.params = 4*d_model*d_model
    res.flops = 8*d_model*d_model*context_length+4*context_length*context_length*d_model
    return res

def transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    context_length: int
):
    return rms_norm(d_model)*2 + mhsa(d_model, num_heads, context_length) + swiglu(d_model, d_ff, context_length)

def transformer_lm(
    vocab_size: int,
    num_layers: int,
    d_model: int,
    d_ff: int,
    num_heads: int,
    context_length: int,
):
    return embedding(vocab_size, d_model)+transformer_block(d_model, num_heads, d_ff, context_length)*num_layers+rms_norm(d_model)+linear(d_model, vocab_size, context_length)

res = transformer_lm(
        vocab_size,
        num_layers,
        d_model,
        d_ff,
        num_heads,
        context_length
    )

print(f"CONTEXT LENGTH: {context_length}")

print(f"params: {res.params}")
print(f"flops : {res.flops}")

print(f"mem   : {res.params*4 / (1024**3)}")


ffn_total = swiglu(
    d_model,
    d_ff,
    context_length
)*num_layers

mhsa_total = mhsa(
    d_model,
    num_heads,
    context_length
)*num_layers

final_ll = linear(
    d_model,
    vocab_size,
    context_length
)

print(f"ffn_portion_flops = {ffn_total.flops / res.flops * 100}")
print(f"mhsa_portion_flops = {mhsa_total.flops / res.flops * 100}")
print(f"final_ll_flops = {final_ll.flops / res.flops * 100}")

context_length = 16384

print(f"CONTEXT LENGTH: {context_length}")

res = transformer_lm(
        vocab_size,
        num_layers,
        d_model,
        d_ff,
        num_heads,
        context_length
    )

print(f"params: {res.params}")
print(f"flops : {res.flops}")

print(f"mem   : {res.params*4 / (1024**3)}")


ffn_total = swiglu(
    d_model,
    d_ff,
    context_length
)*num_layers

mhsa_total = mhsa(
    d_model,
    num_heads,
    context_length
)*num_layers

final_ll = linear(
    d_model,
    vocab_size,
    context_length
)

print(f"ffn_portion_flops = {ffn_total.flops / res.flops * 100}")
print(f"mhsa_portion_flops = {mhsa_total.flops / res.flops * 100}")
print(f"final_ll_flops = {final_ll.flops / res.flops * 100}")