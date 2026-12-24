"""The forward pass of a Granite MoE model as a graph for ClickHouse's ``tensor_run``.

The graph is text: a header, the inputs, one operator per line, then the outputs. Every input and
operator makes a value, numbered from 0 in the order of the lines, and operators name the values
they read. It holds everything ClickHouse needs to know about the model.

Inputs, after the weights in the order of ``weight_list``:

    tokens [n]                                the new tokens
    cos, sin [n, head_dim / 2, 1]             of the angles of rotary position embedding
    mask [n, old + n]                         0 where a token may look, else -inf
    last [1]                                  the index of the last new token, n - 1
    cache [2 * n_layer, n_head_kv, old, head_dim]   keys, then values, of every layer in turn

Outputs: the next token [1, 1], and the cache with old + n tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

from .reader import Config, GGUFModel, TensorInfo


WEIGHTS = ("int8", "q8_0", "float32")


@dataclass(frozen=True)
class Weight:
    """A row of the weights table: a tensor of the model, or the scales of an Int8 matrix."""

    info: TensorInfo
    dtype: str
    shape: tuple[int, ...]
    is_scale: bool = False


def weight_list(g: GGUFModel, weights: str = "int8") -> list[Weight]:
    """The weights of the graph. Row i of the weights table is element i of this list.

    Matrices are stored as [inputs, outputs], the transpose of GGUF: ``matmul`` multiplies rows by them.
    ``weights`` is the type of the matrices: Int8 with a Float32 scale for each output, Q8_0 as it is in
    the file, or Float32. Vectors are always Float32.
    """
    data, scales = [], []
    for info in g.tensor_infos():
        s = info.shape
        if len(s) == 1:
            data.append(Weight(info, "Float32", s))
            continue
        dtype = {"int8": "Int8", "float32": "Float32", "q8_0": "Q8_0" if info.ggml_type == "Q8_0" else "Float32"}[weights]
        data.append(Weight(info, dtype, (*s[:-2], s[-1], s[-2])))
        if dtype == "Int8":
            # the matrices of experts have a scale for each expert and output
            scales.append(Weight(info, "Float32", (*s[:-2], *([1] if len(s) > 2 else []), s[-2]), is_scale=True))
    return data + scales


class _Graph:
    def __init__(self):
        self.lines = ["tensor-graph 1"]

    def op(self, name: str, *args) -> int:
        self.lines.append(" ".join(map(str, (name, *args))))
        return len(self.lines) - 2

    def input(self, dtype: str, shape: tuple[int, ...] | None = None) -> int:
        if shape is None:
            return self.op("input", dtype, "per_row", "unknown")
        return self.op("input", dtype, "shared", "fixed", *shape)

    def scale(self, x: int, factor: float) -> int:
        return self.op("mul", x, self.op("scalar", "Float32", repr(float(factor))))

    def add_scalar(self, x: int, y: float) -> int:
        return self.op("add", x, self.op("scalar", "Float32", repr(float(y))))


# Dimensions of ``reshape``: "=i" is dimension i of the argument, "_" is what remains.
class _Builder(_Graph):
    def __init__(self, g: GGUFModel, weights: str):
        super().__init__()
        self.c = Config.from_gguf(g)
        if self.c.arch != "granitemoe":
            raise NotImplementedError(f"no graph for architecture {self.c.arch!r}, only granitemoe")
        self.w, self.dtypes, self.scales = {}, {}, {}
        for w in weight_list(g, weights):
            id = self.input(w.dtype, w.shape)
            if w.is_scale:
                self.scales[w.info.name] = id
            else:
                self.w[w.info.name], self.dtypes[w.info.name] = id, w.dtype

    def product(self, x: int, weight: str, chosen: int | None = None) -> int:
        """``x`` times a matrix, or times the chosen matrices of experts."""
        pick = lambda v: v if chosen is None else self.op("gather", v, chosen, 0)  # noqa: E731
        y = self.op("matmul", x, pick(self.w[weight]))
        return self.op("mul", y, pick(self.scales[weight])) if weight in self.scales else y

    def embedding(self, tokens: int) -> int:
        """[n, n_embd]"""
        name = "token_embd.weight"
        x = self.op("gather", self.w[name], tokens, 1)  # [n_embd, n_vocab]: an embedding is a column
        if self.dtypes[name] != "Float32":
            x = self.op("dequantize", x)
        if name in self.scales:
            x = self.op("mul", x, self.op("gather", self.scales[name], tokens, 0))
        return self.op("transpose", x, 1, 0)

    def rms_norm(self, x: int, weight: str) -> int:
        mean = self.scale(self.op("reduce_sum", self.op("mul", x, x), 1), 1 / self.c.n_embd)
        root = self.op("sqrt", self.add_scalar(mean, self.c.rms_eps))
        return self.op("mul", self.op("mul", x, self.op("reciprocal", root)), self.w[weight])

    def silu(self, x: int) -> int:
        e = self.op("exp", self.scale(x, -1))
        return self.op("mul", x, self.op("reciprocal", self.add_scalar(e, 1)))

    def rope(self, x: int, rank: int) -> int:
        """Rotate the pairs of adjacent elements of ``x`` [..., n, head_dim]."""
        same = [f"={i}" for i in range(rank - 1)]
        pairs = self.op("reshape", x, *same, "_", 2)
        a, b = (self.op("slice", pairs, rank, i, 1) for i in (0, 1))
        a2 = self.op("add", self.op("mul", a, self.cos), self.op("mul", b, self.minus_sin))
        b2 = self.op("add", self.op("mul", b, self.cos), self.op("mul", a, self.sin))
        return self.op("reshape", self.op("concat", a2, b2, rank), *same, "_")

    def attention(self, layer: int, x: int, old_k: int, old_v: int) -> tuple[int, int, int]:
        """The result, and the keys and values of the new tokens, [n_head_kv, n, head_dim]."""
        c = self.c
        w = lambda kind: f"blk.{layer}.attn_{kind}.weight"  # noqa: E731
        # the heads that share a key/value head are one dimension: [n_head_kv, group, n, head_dim]
        q = self.op("reshape", self.product(x, w("q")), "=0", c.n_head_kv, c.n_head // c.n_head_kv, "_")
        q = self.rope(self.op("transpose", q, 1, 2, 0, 3), 4)
        new_k, new_v = (
            self.op("transpose", self.op("reshape", self.product(x, w(kind)), "=0", c.n_head_kv, "_"), 1, 0, 2)
            for kind in ("k", "v")
        )
        new_k = self.rope(new_k, 3)
        k, v = self.op("concat", old_k, new_k, 1), self.op("concat", old_v, new_v, 1)
        k = self.op("reshape", self.op("transpose", k, 0, 2, 1), "=0", 1, "=1", "=2")
        v = self.op("reshape", v, "=0", 1, "=1", "=2")
        scores = self.op("add", self.scale(self.op("matmul", q, k), c.attn_scale), self.mask)
        mixed = self.op("matmul", self.op("softmax", scores), v)
        mixed = self.op("reshape", self.op("transpose", mixed, 2, 0, 1, 3), "=0", "_")
        return self.product(mixed, w("output")), new_k, new_v

    def experts(self, layer: int, x: int) -> int:
        """The experts with the highest router logits, weighted by the softmax of those logits."""
        k = self.c.n_expert_used
        w = lambda kind: f"blk.{layer}.ffn_{kind}.weight"  # noqa: E731
        logits = self.product(x, w("gate_inp"))
        chosen = self.op("top_k_indices", logits, k)
        share = self.op("reshape", self.op("softmax", self.op("top_k_values", logits, k)), "=0", "=1", 1, 1)
        x = self.op("reshape", x, "=0", 1, 1, "=1")  # [n, experts, 1, features]
        gate, up = (self.product(x, w(kind), chosen) for kind in ("gate_exps", "up_exps"))
        h = self.op("mul", self.silu(gate), up)
        down = self.product(h, w("down_exps"), chosen)
        return self.op("reshape", self.op("reduce_sum", self.op("mul", down, share), 1), "=0", "_")

    def build(self) -> str:
        c = self.c
        tokens = self.input("UInt32")
        self.cos, self.sin, self.mask = (self.input("Float32") for _ in range(3))
        last, cache = self.input("UInt32"), self.input("Float32")
        self.minus_sin = self.scale(self.sin, -1)

        x = self.embedding(tokens)
        x = self.scale(x, c.embedding_scale)
        parts = []
        for layer in range(c.n_layer):
            old_k, old_v = (
                self.op("reshape", self.op("slice", cache, 0, 2 * layer + i, 1), "=1", "=2", "=3") for i in (0, 1)
            )
            h, k, v = self.attention(layer, self.rms_norm(x, f"blk.{layer}.attn_norm.weight"), old_k, old_v)
            x = self.op("add", x, self.scale(h, c.residual_scale))
            h = self.experts(layer, self.rms_norm(x, f"blk.{layer}.ffn_norm.weight"))
            x = self.op("add", x, self.scale(h, c.residual_scale))
            parts += [self.op("reshape", p, 1, "=0", "=1", "=2") for p in (k, v)]
        x = self.rms_norm(self.op("gather", x, last, 0), "output_norm.weight")
        # logit_scale divides every logit, so it does not change which is the highest
        out = "output.weight" if "output.weight" in self.w else "token_embd.weight"
        next_token = self.op("top_k_indices", self.product(x, out), 1)
        # joining neighbours copies each part only a few times
        while len(parts) > 1:
            pairs = [parts[i : i + 2] for i in range(0, len(parts), 2)]
            parts = [self.op("concat", *p, 0) if len(p) == 2 else p[0] for p in pairs]
        self.op("output", next_token, self.op("concat", cache, parts[0], 2))
        return "\n".join(self.lines) + "\n"


def build_graph(g: GGUFModel, weights: str = "int8") -> str:
    return _Builder(g, weights).build()
