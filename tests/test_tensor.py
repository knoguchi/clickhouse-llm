"""Generation with tensor_run, one iteration of the recursion per token, against the numpy reference."""

import json
import shutil

import pytest

from conftest import REPO, make_db, write_moe_gguf, write_qwen_gguf
from reference import Model
from clickhouse_llm.graph import WEIGHTS, build_graph
from clickhouse_llm.load import drop, run_clickhouse
from clickhouse_llm.reader import GGUFModel
from clickhouse_llm.tensor_sql import Q8_SUFFIX, functions_sql, load_tensors, quantize, tokens_select

PROMPTS = ([146, 28, 93, 114], [5], list(range(1, 11)))
N_NEW = 6
MODEL = "tiny-moe.1"  # not a valid name of a table


@pytest.fixture(scope="module", params=WEIGHTS)
def loaded(request, tmp_path_factory):
    if shutil.which("clickhouse") is None:
        pytest.skip("clickhouse not installed")
    tmp = tmp_path_factory.mktemp("tensor")
    if run_clickhouse(tmp / "probe", "SELECT count() FROM system.functions WHERE name = 'tensor_run'").strip() == "0":
        pytest.skip("this clickhouse has no tensor_run")
    path = tmp / "moe.gguf"
    weights = request.param
    write_moe_gguf(path, q8=weights == "q8_0")
    graph = build_graph(GGUFModel(path), weights)
    assert ("Q8_0" in graph, "Int8" in graph) == (weights == "q8_0", weights == "int8")
    db = make_db(path, tmp / "db", MODEL)
    run_clickhouse(db, functions_sql())
    load_tensors(path, db, MODEL, weights, log=lambda *a: None)
    return path, db, weights


class RoundedModel(GGUFModel):
    """The matrices after rounding to Int8."""

    def dequantized(self, name):
        x = super().dequantized(name)
        if x.ndim == 1:
            return x
        values, scale = quantize(x)
        return values * scale


def reference(path, weights):
    return Model((RoundedModel if weights == "int8" else GGUFModel)(path))


def greedy(m, prompt):
    seq = list(prompt)
    for _ in range(N_NEW):
        seq.append(int(m.forward(seq)[-1].argmax()))
    return seq[len(prompt) :]


def select(weights, prompt):
    suffix = Q8_SUFFIX if weights == "q8_0" else ""
    return tokens_select(f"'{MODEL}'", f"{prompt}::Array(UInt32)", str(N_NEW), N_NEW, suffix)


def generate(db, weights, prompt):
    return json.loads(run_clickhouse(db, select(weights, prompt)))


def test_same_tokens_as_the_reference(loaded):
    path, db, weights = loaded
    m = reference(path, weights)
    for prompt in PROMPTS:
        assert generate(db, weights, prompt) == greedy(m, prompt)


def test_same_tokens_as_llm_generate(loaded):
    _, db, weights = loaded
    if weights == "int8":
        pytest.skip("llm_generate does not round")
    function = "llm_generate_q8" if weights == "q8_0" else "llm_generate_tensor"
    a, b = (run_clickhouse(db, f"SELECT {f}('{MODEL}', 'a b', 5)") for f in ("llm_generate", function))
    assert a == b and len(json.loads(a)) == 5


def test_stops_at_stop_token(loaded):
    """The stop token ends the generation and is not part of the result."""
    path, db, weights = loaded
    m = reference(path, weights)
    # a prompt after which not all tokens are the same
    prompt, out = next((p, o) for p in PROMPTS if len(set(o := greedy(m, p))) > 1)
    at = next(i for i in range(1, N_NEW) if out[i] not in out[:i])
    sql = select(weights, prompt)
    stop = "assumeNotNull((SELECT any(stop) FROM models WHERE model = '" + MODEL + "')) AS g_stop"
    assert stop in sql
    assert json.loads(run_clickhouse(db, sql.replace(stop, f"[{out[at]}]::Array(UInt32) AS g_stop"))) == out[:at]


def test_loading_again_replaces_and_drop_removes(loaded):
    path, db, weights = loaded
    before = generate(db, weights, PROMPTS[0])
    load_tensors(path, db, MODEL, weights, log=lambda *a: None)
    assert generate(db, weights, PROMPTS[0]) == before
    drop(db, MODEL, log=lambda *a: None)
    assert run_clickhouse(db, "SELECT count() FROM graphs").strip() == "0"
    assert run_clickhouse(db, "SELECT count() FROM system.tables WHERE name LIKE 'tensors%'").strip() == "0"


def test_other_architectures_are_rejected(tmp_path):
    write_qwen_gguf(tmp_path / "q.gguf", moe=False)
    with pytest.raises(NotImplementedError, match="qwen3"):
        build_graph(GGUFModel(tmp_path / "q.gguf"))


def test_sql_file_is_generated():
    assert (REPO / "sql" / "tensor.sql").read_text() == functions_sql()
