"""The whole generation as one SELECT with a recursive CTE, against the numpy reference."""

import json
import re
import shutil

import numpy as np
import pytest

from conftest import GRANITE_GGUF, REPO, make_db, needs_granite
from reference import Model
from clickhouse_llm.load import run_clickhouse
from clickhouse_llm.reader import GGUFModel
from clickhouse_llm.sql import RecursiveSQL

pytestmark = pytest.mark.skipif(shutil.which("clickhouse") is None, reason="clickhouse not installed")

PROMPT, N_NEW = [146, 28, 93, 114], 3


@pytest.fixture
def loaded(tiny_any, tmp_path):
    path = tiny_any
    return make_db(path, tmp_path / "db", "m"), Model(GGUFModel(path))


def generate(db, m, stop=()):
    sql = RecursiveSQL("'m'", stop).query(PROMPT, N_NEW)
    rows = [json.loads(line) for line in run_clickhouse(db, sql).splitlines()]
    tokens = [tok for pos, tok, _ in rows if len(PROMPT) <= pos < len(PROMPT) + N_NEW]
    return tokens, np.array([x for _, _, x in rows], dtype=np.float32)


def greedy(m):
    seq = list(PROMPT)
    for _ in range(N_NEW):
        seq.append(int(m.forward(seq)[-1].argmax()))
    return seq


def test_query_is_one_pure_select(loaded):
    _, m = loaded
    sql = RecursiveSQL("'m'").query(PROMPT, N_NEW)
    assert sql.startswith("WITH RECURSIVE")
    assert ";" not in sql
    assert not re.search(r"\b(INSERT|CREATE|ALTER|DROP)\b", sql)


def test_generation_in_one_select(loaded):
    db, m = loaded
    seq = greedy(m)
    tokens, logits = generate(db, m)
    assert tokens == seq[len(PROMPT) :]
    np.testing.assert_allclose(logits, m.forward(seq), rtol=1e-4, atol=1e-4)


def test_generation_stops_at_stop_token(loaded):
    """With a later greedy token as a stop token, generation ends there (the stop token is the last)."""
    db, m = loaded
    out = greedy(m)[len(PROMPT) :]
    at = next((i for i in range(1, len(out)) if out[i] not in out[:i]), None)
    if at is None:
        pytest.skip("no greedy token differs from the ones before it")
    tokens, _ = generate(db, m, stop=(out[at],))
    assert tokens == out[: at + 1]


@needs_granite
def test_schema_has_the_generated_functions(capsys):
    """sql/schema.sql carries exactly what `clickhouse-llm functions` prints for Granite."""
    from clickhouse_llm.cli import main

    main(["functions"])
    assert capsys.readouterr().out in (REPO / "sql" / "schema.sql").read_text()


def test_two_models_in_one_database(tmp_path):
    """Two models side by side: the model name picks one; each partition is one part after the
    load, with no replaced parts left; dropping one model leaves the other."""
    from conftest import write_moe_gguf, write_qwen_gguf
    from clickhouse_llm.load import drop, load_gguf, load_model_row

    g, q = tmp_path / "g.gguf", tmp_path / "q.gguf"
    write_moe_gguf(g)
    write_qwen_gguf(q, moe=False)
    db = make_db(g, tmp_path / "db", "tiny-granite")
    # Start with stale metadata. Reloading must replace it and preserve Granite's row.
    load_model_row(g, db, "tiny-qwen3", log=lambda *a: None)
    load_gguf(q, db, "tiny-qwen3", log=lambda *a: None)
    assert run_clickhouse(db, "SELECT model FROM models ORDER BY model FORMAT TSV").split() == [
        "tiny-granite", "tiny-qwen3"
    ]
    for name, path in (("tiny-granite", g), ("tiny-qwen3", q)):
        m = Model(GGUFModel(path))
        rows = [json.loads(line) for line in run_clickhouse(db, RecursiveSQL(f"'{name}'").query(PROMPT, N_NEW)).splitlines()]
        np.testing.assert_allclose(np.array([x for _, _, x in rows], dtype=np.float32), m.forward(greedy(m)), rtol=1e-4, atol=1e-4)
    parts = run_clickhouse(
        db,
        "SELECT table, partition, countIf(active), countIf(NOT active) FROM system.parts "
        "WHERE database = currentDatabase() GROUP BY table, partition FORMAT JSONCompactEachRow",
    )
    parts = [json.loads(line) for line in parts.splitlines()]
    assert {p[1] for p in parts} == {"tiny-granite", "tiny-qwen3"}
    assert all(p[2] == 1 and p[3] == 0 for p in parts), parts
    drop(db, "tiny-granite", log=lambda *a: None)
    left = run_clickhouse(db, "SELECT DISTINCT model FROM vocab UNION DISTINCT SELECT model FROM models FORMAT TSV").split()
    assert left == ["tiny-qwen3"]
