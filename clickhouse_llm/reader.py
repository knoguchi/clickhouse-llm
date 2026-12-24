"""Read a GGUF file into plain Python/numpy structures.

Conventions:
- ggml dims (``ne``) are the reverse of numpy shape. We always work in numpy order.
- A "row" is one vector along the LAST numpy axis (= ggml ``ne0``).
- For ``*_exps`` (MoE) tensors the FIRST numpy axis is the expert index.
- Tensors outside ``blk.N.`` get ``layer = -1``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

@dataclass(frozen=True)
class TensorInfo:
    name: str          # full GGUF name, e.g. "blk.20.ffn_down.weight"
    layer: int         # -1 when not inside a block
    kind: str          # e.g. "ffn_down", "attn_q", "token_embd", "attn_q.bias"
    shape: tuple[int, ...]  # numpy order
    ggml_type: str
    n_elements: int


def parse_tensor_name(name: str) -> tuple[int, str]:
    """Return (layer, kind) for a GGUF tensor name.

    ``blk.20.ffn_down.weight`` -> (20, "ffn_down")
    ``blk.3.attn_q.bias``      -> (3, "attn_q.bias")
    ``token_embd.weight``      -> (-1, "token_embd")
    """
    layer = -1
    rest = name
    m = _BLOCK_RE.match(name)
    if m:
        layer = int(m.group(1))
        rest = m.group(2)
    if rest.endswith(".weight"):
        rest = rest[: -len(".weight")]
    return layer, rest


class GGUFModel:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.reader = GGUFReader(self.path)
        self._tensors = {t.name: t for t in self.reader.tensors}

    # ---------------------------------------------------------------- metadata
    def field_value(self, key: str) -> Any:
        field = self.reader.get_field(key)
        return None if field is None else field.contents()

    # ----------------------------------------------------------------- tensors
    def tensor_infos(self) -> list[TensorInfo]:
        infos = []
        for t in self.reader.tensors:
            layer, kind = parse_tensor_name(t.name)
            infos.append(
                TensorInfo(
                    name=t.name,
                    layer=layer,
                    kind=kind,
                    shape=tuple(int(d) for d in reversed(t.shape.tolist())),
                    ggml_type=t.tensor_type.name,
                    n_elements=int(t.n_elements),
                )
            )
        return infos

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def dequantized(self, name: str) -> np.ndarray:
        """Return the tensor as float32 in numpy order."""
        t = self._tensors[name]
        shape = tuple(int(d) for d in reversed(t.shape.tolist()))
        try:
            arr = dequantize(t.data, t.tensor_type)
        except NotImplementedError as e:
            raise NotImplementedError(f"{name}: cannot dequantize ggml type {t.tensor_type.name}") from e
        return np.ascontiguousarray(arr, dtype=np.float32).reshape(shape)

    def data_bytes(self, name: str) -> np.ndarray:
        """Return the bytes of the tensor as they are in the file."""
        return self._tensors[name].data.reshape(-1).view(np.uint8)

    # ------------------------------------------------------------------- vocab
    def tokens(self) -> list[str]:
        return self.field_value("tokenizer.ggml.tokens") or []

    def token_types(self) -> list[int]:
        return self.field_value("tokenizer.ggml.token_type") or []

# The GGUF architectures (general.architecture) the loader reads. These are llama.cpp's names for a
# kind of network, not model names: Qwen3 0.6B is a qwen3, Qwen3 30B-A3B a qwen3moe.
ARCHS = ("granitemoe", "qwen3", "qwen3moe")

# GGUF doesn't record which elements RoPE pairs up; llama.cpp decides by architecture
# (llama_model_rope_type). These rotate the two halves of a head, the rest adjacent elements.
NEOX_ROPE = {"qwen3", "qwen3moe"}


@dataclass(frozen=True)
class Config:
    arch: str
    n_layer: int
    n_embd: int
    n_ff: int
    n_head: int
    n_head_kv: int
    head_dim: int
    rope_base: float
    rms_eps: float
    attn_scale: float
    embedding_scale: float
    residual_scale: float
    logit_scale: float               # logits are divided by this
    n_expert: int                    # 0 for a dense FFN
    n_expert_used: int
    qk_norm: bool                    # RMSNorm on each head of q and k before RoPE (Qwen3)
    rope_neox: bool                  # rotate (i, i + head_dim/2) instead of adjacent pairs (2m, 2m+1)

    @classmethod
    def from_gguf(cls, m: GGUFModel) -> "Config":
        """Hyperparameters of a Granite MoE (``granitemoe``), Qwen3 (``qwen3``) or Qwen3 MoE
        (``qwen3moe``) GGUF file."""
        arch = m.field_value("general.architecture")
        if arch not in ARCHS:
            raise NotImplementedError(f"architecture {arch!r} is not supported, only {', '.join(ARCHS)}")
        g = lambda k, default=None: (  # noqa: E731
            v if (v := m.field_value(f"{arch}.{k}")) is not None else default
        )
        n_embd, n_head = int(g("embedding_length")), int(g("attention.head_count"))
        head_dim = int(g("attention.key_length", n_embd // n_head))
        return cls(
            arch=arch,
            n_layer=int(g("block_count")),
            n_embd=n_embd,
            n_ff=int(g("expert_feed_forward_length", g("feed_forward_length"))),
            n_head=n_head,
            n_head_kv=int(g("attention.head_count_kv", n_head)),
            head_dim=head_dim,
            rope_base=float(g("rope.freq_base", 10000.0)),
            rms_eps=float(g("attention.layer_norm_rms_epsilon")),
            attn_scale=float(g("attention.scale", head_dim**-0.5)),
            embedding_scale=float(g("embedding_scale", 1.0)),
            residual_scale=float(g("residual_scale", 1.0)),
            logit_scale=float(g("logit_scale", 1.0)),
            n_expert=int(g("expert_count", 0)),
            n_expert_used=int(g("expert_used_count", 0)),
            qk_norm=m.has_tensor("blk.0.attn_q_norm.weight"),
            rope_neox=arch in NEOX_ROPE,
        )

    def stop_tokens(self, m: GGUFModel) -> tuple[int, ...]:
        """Token ids that end generation: the end-of-sequence token, and for chat models the
        end-of-turn and end-of-text tokens, which llama.cpp also stops at."""
        ids = [m.field_value(f"tokenizer.ggml.{k}_token_id") for k in ("eos", "eot")]
        toks = m.tokens()
        ids += [toks.index(t) for t in ("<|im_end|>", "<|endoftext|>") if t in toks]
        return tuple(sorted({int(i) for i in ids if i is not None}))
