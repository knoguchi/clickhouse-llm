"""clickhouse-llm: fill the tables from a GGUF file, or print the CREATE FUNCTION statements."""

from __future__ import annotations

import argparse
import sys

from .graph import WEIGHTS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="clickhouse-llm")
    sub = p.add_subparsers(dest="cmd", required=True)

    ld = sub.add_parser("load", help="fill the tables of sql/schema.sql from a GGUF file")
    ld.add_argument("gguf")
    ld.add_argument("--db", required=True, help="ClickHouse data directory, with sql/schema.sql already run on it")
    ld.add_argument("--model", required=True, help="the model's name: the first argument of queryLLM")

    stage = sub.add_parser("load-stage", help="load a contiguous layer range from a GGUF file")
    stage.add_argument("gguf")
    stage.add_argument("--db", required=True)
    stage.add_argument("--model", required=True)
    stage.add_argument("--start", required=True, type=int, help="first layer, inclusive")
    stage.add_argument("--end", required=True, type=int, help="last layer boundary, exclusive")

    sub.add_parser("distributed-functions", help="print the CREATE FUNCTION statement of sql/distributed.sql")
    sub.add_parser("staged-functions", help="print the CREATE FUNCTION statements of sql/staged.sql")
    sub.add_parser("kv-cache-schema", help="print the shared KV cache DDL of sql/kv_cache.sql")

    tl = sub.add_parser("load-tensors", help="load the graph and the weights that llm_generate_tensor or llm_generate_q8 needs, after load")
    tl.add_argument("gguf")
    tl.add_argument("--db", required=True)
    tl.add_argument("--model", required=True)
    tl.add_argument("--weights", choices=WEIGHTS, default="int8", help="the type of the matrices; q8_0 is for llm_generate_q8")
    sub.add_parser("tensor-functions", help="print sql/tensor.sql")

    dr = sub.add_parser("drop", help="remove a model from a data directory")
    dr.add_argument("--db", required=True)
    dr.add_argument("--model", required=True)

    fn = sub.add_parser("functions", help="print the CREATE FUNCTION statements of sql/schema.sql")
    fn.add_argument("--n", type=int, default=32, help="most tokens queryLLM generates")
    fn.add_argument("--max-tokens", type=int, default=256, help="most tokens llm_generate generates")

    a = p.parse_args(argv)
    if a.cmd == "load":
        from .load import load_gguf

        load_gguf(a.gguf, a.db, a.model)
    elif a.cmd == "load-stage":
        from .load import load_stage

        load_stage(a.gguf, a.db, a.model, a.start, a.end)
    elif a.cmd == "distributed-functions":
        from .distributed_sql import functions_sql

        sys.stdout.write(functions_sql())
    elif a.cmd == "staged-functions":
        from .staged_sql import functions_sql

        sys.stdout.write(functions_sql())
    elif a.cmd == "kv-cache-schema":
        from .staged_sql import kv_cache_sql

        sys.stdout.write(kv_cache_sql())
    elif a.cmd == "load-tensors":
        from .tensor_sql import load_tensors

        load_tensors(a.gguf, a.db, a.model, a.weights)
    elif a.cmd == "tensor-functions":
        from .tensor_sql import functions_sql

        sys.stdout.write(functions_sql())
    elif a.cmd == "drop":
        from .load import drop

        drop(a.db, a.model)
    else:
        from .sql import functions_sql

        sys.stdout.write(functions_sql(a.n, a.max_tokens))
    return 0


if __name__ == "__main__":
    sys.exit(main())
