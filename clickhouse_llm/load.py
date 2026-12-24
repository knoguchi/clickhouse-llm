"""Fill the tables of sql/schema.sql from a GGUF file, through clickhouse-local.

The tables must exist: create them first by running sql/schema.sql on the same data directory."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import time
from pathlib import Path

from .sql import _quote


STAGE_TABLE_SQL = """CREATE TABLE IF NOT EXISTS llm_pipeline_stages
(
    model String,
    layer_start UInt32,
    layer_end UInt32,
    n_layer UInt32,
    hidden_size UInt32,
    checkpoint String
)
ENGINE = MergeTree PARTITION BY model ORDER BY model;"""


def clickhouse_binary() -> str:
    exe = shutil.which("clickhouse")
    if exe is None:
        raise FileNotFoundError("clickhouse binary not found on PATH")
    return exe


def run_clickhouse(
    db_path: str | Path,
    sql: str,
    params: dict[str, str] | None = None,
    lock_wait: float = 600.0,
) -> str:
    """Run SQL with clickhouse-local against a data directory.

    Only one clickhouse-local process can open a data directory at a time; while another
    holds it (Code 76), wait and retry for up to ``lock_wait`` seconds.
    """
    cmd = [clickhouse_binary(), "local", "--path", str(db_path), "--multiquery"]
    sql_file = None
    if len(sql) > 100_000:  # too long for a command-line argument
        import tempfile

        sql_file = tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False)
        sql_file.write(sql)
        sql_file.close()
        cmd += ["--queries-file", sql_file.name]
    else:
        cmd += ["--query", sql]
    for k, v in (params or {}).items():
        cmd.append(f"--param_{k}={v}")
    deadline = time.monotonic() + lock_wait
    try:
        while True:
            # no stdin: clickhouse-local reads a non-terminal stdin as data, and a SELECT without
            # FROM then returns one row per line of it
            res = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if res.returncode == 0:
                return res.stdout
            if "Cannot lock file" in res.stderr and time.monotonic() < deadline:
                time.sleep(0.2 + random.random() * 0.3)
                continue
            raise RuntimeError(f"clickhouse local failed:\n{res.stderr}")
    finally:
        if sql_file is not None:
            os.unlink(sql_file.name)


def _vec_array(mat):
    """One list<float32> per row, for Parquet. int64 offsets so big embedding tables don't overflow."""
    import numpy as np
    import pyarrow as pa

    mat = np.ascontiguousarray(mat, dtype=np.float32)
    n_rows, dim = mat.shape
    offsets = pa.array(np.arange(0, (n_rows + 1) * dim, dim, dtype=np.int64))
    return pa.LargeListArray.from_arrays(offsets, pa.array(mat.reshape(-1)))


def _vec_arrays(mats):
    """``_vec_array`` of several matrices one after another; their widths may differ
    (Qwen3's attn_output reads n_head * head_dim, wider than the model)."""
    import numpy as np
    import pyarrow as pa

    mats = [np.ascontiguousarray(m, dtype=np.float32) for m in mats]
    lengths = np.concatenate([np.full(len(m), m.shape[1], np.int64) for m in mats])
    offsets = pa.array(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    return pa.LargeListArray.from_arrays(offsets, pa.array(np.concatenate([m.reshape(-1) for m in mats])))



def load_vectors(
    gguf_path: str | Path, db_path: str | Path, model: str, log=print, *, layers: range | None = None, output: bool = True,
) -> None:
    """Load every 1-D tensor (norm weights, biases) of a GGUF into ``vectors``."""
    import tempfile

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .reader import GGUFModel

    g = GGUFModel(gguf_path)
    infos = [
        i for i in g.tensor_infos()
        if len(i.shape) == 1 and (
            layers is None or i.layer in layers or (i.kind == "output_norm" and output)
        )
    ]
    db = Path(db_path)
    db.mkdir(parents=True, exist_ok=True)
    m = _quote(model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "vectors.parquet"
        pq.write_table(
            pa.table(
                {
                    "model": [model] * len(infos),
                    "kind": [i.kind for i in infos],
                    "layer": pa.array([i.layer for i in infos], pa.int32()),
                    # lengths differ (e.g. k/v biases), so a plain list column
                    "vec": pa.array(
                        [np.asarray(g.dequantized(i.name), np.float32) for i in infos], pa.large_list(pa.float32())
                    ),
                }
            ),
            path,
        )
        run_clickhouse(
            db,
            f"ALTER TABLE vectors DROP PARTITION {m};"
            + f"\nINSERT INTO vectors SELECT * FROM file({_quote(str(path))}, Parquet);",
        )
    log(f"  vectors: {len(infos)} ({', '.join(sorted({i.kind for i in infos}))})")


ATTENTION_KINDS = ("attn_q", "attn_k", "attn_v", "attn_output")


def load_attention(
    gguf_path: str | Path, db_path: str | Path, model: str, log=print, *, layers: range | None = None,
) -> None:
    """Load the attention projections (attn_q/k/v/output) into ``weights``, one row per output dim."""
    import tempfile

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .reader import GGUFModel

    g = GGUFModel(gguf_path)
    db = Path(db_path)
    db.mkdir(parents=True, exist_ok=True)
    m = _quote(model)
    run_clickhouse(
        db,
        f"ALTER TABLE weights DROP PARTITION {m};",
    )
    infos = [i for i in g.tensor_infos() if i.kind in ATTENTION_KINDS and (layers is None or i.layer in layers)]
    with tempfile.TemporaryDirectory() as tmp:
        for layer in sorted({i.layer for i in infos}):
            cols = {"model": [], "tensor": [], "layer": [], "row_id": [], "vec": []}
            mats = []
            for i in (i for i in infos if i.layer == layer):
                W = g.dequantized(i.name)  # (out, in): row r is output dim r
                mats.append(W)
                cols["tensor"] += [i.kind] * len(W)
                cols["row_id"].append(np.arange(len(W), dtype=np.uint32))
            n = sum(len(W) for W in mats)
            path = Path(tmp) / "attn.parquet"
            pq.write_table(
                pa.table(
                    {
                        "model": [model] * n,
                        "tensor": cols["tensor"],
                        "layer": pa.array(np.full(n, layer, np.int32)),
                        "expert": pa.array(np.zeros(n, np.uint16)),
                        "row_id": pa.array(np.concatenate(cols["row_id"])),
                        "vec": _vec_arrays(mats),
                    }
                ),
                path,
            )
            run_clickhouse(db, f"INSERT INTO weights SELECT * FROM file({_quote(str(path))}, Parquet);")
    log(f"  attention: {len(infos)} projections in {len({i.layer for i in infos})} layers")


def load_embeddings(
    gguf_path: str | Path, db_path: str | Path, model: str, log=print, *,
    embeddings: bool = True, output: bool = True,
) -> None:
    """Load the input embedding into ``vocab`` and the output projection into ``unembed``
    (a copy of the embedding when the model ties them)."""
    import tempfile

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .reader import GGUFModel

    g = GGUFModel(gguf_path)
    db = Path(db_path)
    db.mkdir(parents=True, exist_ok=True)
    m = _quote(model)
    tied = not g.has_tensor("output.weight")
    with tempfile.TemporaryDirectory() as tmp:
        sql = f"ALTER TABLE vocab DROP PARTITION {m};\nALTER TABLE unembed DROP PARTITION {m};"
        if embeddings:
            E = g.dequantized("token_embd.weight")
            n = len(E)
            texts = list(g.tokens()) or [str(i) for i in range(n)]
            types = list(g.token_types()) or [1] * n
            vpath = Path(tmp) / "vocab.parquet"
            pq.write_table(
                pa.table(
                    {
                        "model": [model] * n,
                        "token_id": pa.array(np.arange(n, dtype=np.uint32)),
                        "text": texts[:n],
                        "token_type": pa.array(np.asarray(types[:n], np.uint8)),
                        "vec": _vec_array(E),
                    }
                ),
                vpath,
            )
            sql += f"\nINSERT INTO vocab SELECT * FROM file({_quote(str(vpath))}, Parquet);"
            del E
        if output and tied and embeddings:
            sql += f"\nINSERT INTO unembed SELECT model, token_id, vec FROM vocab WHERE model = {m};"
        elif output:
            U = g.dequantized("token_embd.weight" if tied else "output.weight")
            upath = Path(tmp) / "unembed.parquet"
            pq.write_table(
                pa.table(
                    {
                        "model": [model] * len(U),
                        "token_id": pa.array(np.arange(len(U), dtype=np.uint32)),
                        "vec": _vec_array(U),
                    }
                ),
                upath,
            )
            sql += f"\nINSERT INTO unembed SELECT * FROM file({_quote(str(upath))}, Parquet);"
        run_clickhouse(db, sql)
    if embeddings:
        log(f"  embeddings: {n} tokens")
    if output:
        log(f"  output projection: {'tied' if tied else 'output.weight'}")


def load_merges(gguf_path: str | Path, db_path: str | Path, model: str, log=print) -> None:
    """Load the tokenizer's BPE merges ("left right", in rank order) into ``merges``."""
    import tempfile

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .reader import GGUFModel

    g = GGUFModel(gguf_path)
    pairs = [s.split(" ", 1) for s in g.field_value("tokenizer.ggml.merges") or []]
    m = _quote(model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "merges.parquet"
        pq.write_table(
            pa.table(
                {
                    "model": [model] * len(pairs),
                    "left": [p[0] for p in pairs],
                    "right": [p[1] for p in pairs],
                    "rank": pa.array(np.arange(1, len(pairs) + 1, dtype=np.uint32)),
                }
            ),
            path,
        )
        run_clickhouse(
            db_path,
            f"ALTER TABLE merges DROP PARTITION {m};"
            + f"\nINSERT INTO merges SELECT * FROM file({_quote(str(path))}, Parquet);",
        )
    log(f"  merges: {len(pairs)}")


def model_row(model: str, g) -> dict:
    """The row of ``models`` for a GGUF file: hyperparameters, stop tokens, tokenizer and chat template."""
    from .reader import Config
    from .tokenizer import tokenizer_row

    c = Config.from_gguf(g)
    return dict(
        model=model,
        arch=c.arch,
        n_layer=c.n_layer,
        n_head=c.n_head,
        n_head_kv=c.n_head_kv,
        head_dim=c.head_dim,
        rope_base=c.rope_base,
        rope_neox=int(c.rope_neox),
        rms_eps=c.rms_eps,
        attn_scale=c.attn_scale,
        embedding_scale=c.embedding_scale,
        residual_scale=c.residual_scale,
        logit_scale=c.logit_scale,
        n_expert_used=max(1, c.n_expert_used),
        stop=list(c.stop_tokens(g)),
        **tokenizer_row(g),
    )


def _sql_value(v) -> str:
    from .tokenizer import lit

    if isinstance(v, str):
        return lit(v)
    if isinstance(v, list):
        return "[" + ", ".join(map(str, v)) + "]"
    return repr(v)  # ints, and floats exactly (repr round-trips)


def load_model_row(gguf_path: str | Path, db_path: str | Path, model: str, log=print) -> None:
    """Write the model's row of ``models``."""
    from .reader import GGUFModel

    row = model_row(model, GGUFModel(gguf_path))
    values = ", ".join(_sql_value(v) for v in row.values())
    run_clickhouse(
        db_path,
        # models is a key-value table (EmbeddedRocksDB): the INSERT replaces the model's row
        f"INSERT INTO models ({', '.join(row)}) VALUES ({values});",
    )
    log(f"  models: {model}")


def load_gguf(
    gguf_path: str | Path, db_path: str | Path, model: str, log=print, *, layers: range | None = None, output: bool = True, embeddings: bool = True,
) -> None:
    """Load everything inference needs straight from the GGUF, one layer at a time.

    Writes ``ffn_neurons`` (gate, up, value per neuron; experts included, a dense FFN as expert 0),
    ``router`` (one zero key for a dense FFN), then ``vectors``, the attention ``weights``, ``vocab`` and ``unembed``.
    """
    import tempfile

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .reader import GGUFModel

    g = GGUFModel(gguf_path)
    db = Path(db_path)
    db.mkdir(parents=True, exist_ok=True)
    m = _quote(model)
    run_clickhouse(
        db,
        STAGE_TABLE_SQL + f"\nALTER TABLE llm_pipeline_stages DROP PARTITION {m};"
        f"\nALTER TABLE ffn_neurons DROP PARTITION {m};\nALTER TABLE router DROP PARTITION {m};",
    )

    if layers is None:
        layer_ids = sorted({i.layer for i in g.tensor_infos() if i.layer >= 0})
    else:
        layer_ids = layers
    with tempfile.TemporaryDirectory() as tmp:
        for layer in layer_ids:
            p = f"blk.{layer}."
            moe = g.has_tensor(p + "ffn_gate_inp.weight")
            if moe:
                G, U, D = (g.dequantized(p + f"ffn_{n}_exps.weight") for n in ("gate", "up", "down"))
            else:  # a dense FFN is one expert, expert 0
                G, U, D = (g.dequantized(p + f"ffn_{n}.weight")[None] for n in ("gate", "up", "down"))
            n_exp, n_ff, _ = G.shape
            path = Path(tmp) / "neurons.parquet"
            pq.write_table(
                pa.table(
                    {
                        "model": [model] * (n_exp * n_ff),
                        "layer": pa.array(np.full(n_exp * n_ff, layer, np.int32)),
                        "expert": pa.array(np.repeat(np.arange(n_exp, dtype=np.uint16), n_ff)),
                        "neuron_id": pa.array(np.tile(np.arange(n_ff, dtype=np.uint32), n_exp)),
                        "gate": _vec_array(G.reshape(n_exp * n_ff, -1)),
                        "up": _vec_array(U.reshape(n_exp * n_ff, -1)),
                        # down is (expert, n_embd, n_ff): neuron i's output vector is column i
                        "value": _vec_array(D.transpose(0, 2, 1).reshape(n_exp * n_ff, -1)),
                    }
                ),
                path,
            )
            sql = f"INSERT INTO ffn_neurons SELECT * FROM file({_quote(str(path))}, Parquet);"
            # a dense FFN is one expert with a zero router key: its router weight is exp(0) / exp(0) = 1
            R = g.dequantized(p + "ffn_gate_inp.weight") if moe else np.zeros((1, G.shape[2]), np.float32)
            rpath = Path(tmp) / "router.parquet"
            pq.write_table(
                pa.table(
                    {
                        "model": [model] * R.shape[0],
                        "layer": pa.array(np.full(R.shape[0], layer, np.int32)),
                        "expert": pa.array(np.arange(R.shape[0], dtype=np.uint16)),
                        "key": _vec_array(R),
                    }
                ),
                rpath,
            )
            sql += f"\nINSERT INTO router SELECT * FROM file({_quote(str(rpath))}, Parquet);"
            run_clickhouse(db, sql)
            log(f"  layer {layer}: {n_exp} expert(s) x {n_ff} neurons")
    log(
        run_clickhouse(
            db,
            f"SELECT 'ffn_neurons', count() FROM ffn_neurons WHERE model = {m} "
            f"UNION ALL SELECT 'router', count() FROM router WHERE model = {m} FORMAT TSV",
        ).strip()
    )
    load_vectors(gguf_path, db_path, model, log=log, layers=layers, output=output)
    load_attention(gguf_path, db_path, model, log=log, layers=layers)
    load_embeddings(gguf_path, db_path, model, log=log, embeddings=embeddings, output=output)
    if embeddings:
        load_merges(gguf_path, db_path, model, log=log)
    else:
        run_clickhouse(db, f"ALTER TABLE merges DROP PARTITION {m};")
    load_model_row(gguf_path, db_path, model, log=log)
    compact(db_path, model, log=log)


# the tables partitioned by model (models itself is a key-value table, one row per model)
TABLES = ("vocab", "unembed", "weights", "ffn_neurons", "vectors", "router", "merges")


def compact(db_path: str | Path, model: str, log=print) -> None:
    """Merge the model's partition of every table into one part, so that no merge starts later, in
    the middle of a query (clickhouse-local would stop it half-way and leave its files behind).
    Replaced parts are removed only while a session is open (old_parts_lifetime of the tables), so
    short sessions wait until none is left, for at most a minute.

    Right after a big load, background merges already hold the parts, and OPTIMIZE FINAL waits for
    them only lock_acquire_timeout seconds (120 by default) before it gives up, silently unless
    optimize_throw_if_noop. So it waits as long as they take, and the tables are checked to be one
    part each."""
    m = _quote(model)
    tables = ", ".join(map(_quote, TABLES))
    # the tables whose partition of the model is still more than one part, in one session
    busy = (
        f"SELECT table FROM system.parts WHERE database = currentDatabase() AND table IN ({tables}) "
        f"AND partition = {m} AND active = 1 GROUP BY table HAVING count() > 1 FORMAT TSV"
    )
    for _ in range(10):
        todo = run_clickhouse(db_path, busy).split()
        if not todo:
            break
        try:
            run_clickhouse(
                db_path,
                "".join(
                    f"OPTIMIZE TABLE {t} PARTITION {m} FINAL SETTINGS optimize_throw_if_noop = 1, "
                    "lock_acquire_timeout = 86400;\n"
                    for t in todo
                ),
            )
        except RuntimeError as e:
            if "OPTIMIZE" not in str(e) and "merge" not in str(e).lower():
                raise
            time.sleep(2)  # the parts were busy; try again in a new session
    else:
        raise RuntimeError(f"{', '.join(todo)}: the partition of {model} is still more than one part")
    old = "SELECT count() FROM system.parts WHERE database = currentDatabase() AND active = 0 FORMAT TSV"
    for _ in range(30):
        if int(run_clickhouse(db_path, f"SELECT sleep(2) FORMAT Null;\n{old}").strip()) == 0:
            break
    log(f"  compacted {model}")


def drop(db_path: str | Path, model: str, log=print) -> None:
    """Remove a model: its partition of every table."""
    from .tensor_sql import GRAPHS_TABLE_SQL, stored_name, tensor_table

    m = _quote(model)
    tensors = "".join(
        f"ALTER TABLE graphs DROP PARTITION {_quote(name)};\nDROP TABLE IF EXISTS {tensor_table(name)} SYNC;\n"
        for name in (model, stored_name(model, "q8_0"))
    )
    run_clickhouse(
        db_path,
        STAGE_TABLE_SQL + f"\nALTER TABLE llm_pipeline_stages DROP PARTITION {m};\n"
        + GRAPHS_TABLE_SQL + "\n" + tensors
        + "".join(f"ALTER TABLE {t} DROP PARTITION {m};\n" for t in TABLES) + f"DELETE FROM models WHERE model = {m};",
    )
    log(f"  dropped {model}")


def load_stage(gguf_path: str | Path, db_path: str | Path, model: str, start: int, end: int) -> None:
    """Load the half-open layer range [start, end) into an offline ClickHouse data directory."""
    import hashlib

    from .reader import Config, GGUFModel

    gguf = GGUFModel(gguf_path)
    config = Config.from_gguf(gguf)
    if not 0 <= start < end <= config.n_layer:
        raise ValueError(f"expected 0 <= start < end <= {config.n_layer}")
    available = {info.layer for info in gguf.tensor_infos()}
    if not set(range(start, end)) <= available:
        raise ValueError("GGUF is missing layers in the requested range")

    with open(gguf_path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    load_gguf(
        gguf_path, db_path, model, layers=range(start, end),
        embeddings=start == 0, output=end == config.n_layer,
    )
    run_clickhouse(
        db_path,
        f"INSERT INTO llm_pipeline_stages VALUES "
        f"({_quote(model)}, {start}, {end}, {config.n_layer}, {config.n_embd}, '{digest}');",
    )
