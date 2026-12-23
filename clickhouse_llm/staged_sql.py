"""Generate the SQL for stage-sized HTTP requests between ClickHouse servers.

The KV cache lives in a Keeper-backed ``llm_kv_cache`` table that every stage reads
and writes, so no node holds the state of a generation. A ``SELECT`` cannot write,
so the stage query returns the rows to persist and the HTTP handler feeds them to a
second handler through a direct HTTP dictionary, whose INSERT is its only statement.
"""

from __future__ import annotations

from .sql import EMPTY, MAX_LAYERS, RecursiveSQL, rms_norm

# The wire format uses JSON for row metadata and base64-packed Float32 vectors.
# Keeping the floats in binary avoids rounding and reduces the KV transfer size.
WIRE_ROW = "Tuple(String, Int32, UInt32, UInt32, String, String)"
WIRE_ROWS = f"Array({WIRE_ROW})"
# What the stage hands to the KV writer: (key, packed k, packed v).
KV_ROW = "Tuple(String, Int32, UInt32, String, String)"
KV_ROWS = f"Array({KV_ROW})"

KV_TABLE = "llm_kv_cache"
KV_KEEPER_PATH = "/llm_kv_cache"


class StageSQL(RecursiveSQL):
    """Run a contiguous range of layers against the worker's local weight tables."""

    def __init__(self):
        super().__init__("stage_model", layer_limit="stage_end")

    def _stage_head(self) -> str:
        """Only the last position on the last stage needs a greedy prediction."""
        return f"""SELECT 'tok' AS o_kind, toInt32(stage_end) AS o_layer, toUInt32(0) AS o_t,
       f.pos + 1 AS o_pos, argMax(u.token_id, dotProduct(u.vec, f.h)) AS o_token,
       {EMPTY} AS o_x, {EMPTY} AS o_v, toUInt32(0) AS o_lim
FROM (SELECT token_id, vec, toUInt8(1) AS one FROM unembed WHERE model = stage_model) AS u
INNER JOIN
(
    SELECT s.pos AS pos, {rms_norm('s.x', 'nw.vec')} AS h, toUInt8(1) AS one
    FROM r AS s CROSS JOIN {self.vector_rel('output_norm', '(-1)')} AS nw
    WHERE s.kind = 'x' AND s.layer = stage_end AND stage_end = g_n_layer
    ORDER BY s.pos DESC LIMIT 1
) AS f ON u.one = f.one
GROUP BY f.pos"""

    def _cached_kv(self) -> str:
        """The KV rows of this stage's layers for every position before the input's first one.

        Addressed by exact key: a KeeperMap row is one znode, and a key-list predicate is
        pushed down, while any other predicate reads every znode of the table.
        """
        return f"""SELECT 'kv' AS kind, c.layer AS layer, c.pos AS pos, toUInt32(0) AS token,
               c.x AS x, c.v AS v
        FROM {KV_TABLE} AS c
        WHERE c.key IN
        (
            SELECT llm_kv_key(stage_model, stage_session, l.layer, p.pos)
            FROM (SELECT arrayJoin(range(stage_start, stage_end)) AS layer) AS l
            CROSS JOIN (SELECT arrayJoin(range(stage_first_pos)) AS pos) AS p
        )"""

    def forward(self) -> str:
        step = self._state_union([self._carry(), self._layer_branch("new_kv"), self._stage_head()])
        return f"""WITH RECURSIVE
decode_stage_request_ AS stage_payload,
JSONExtract(stage_payload, 'Tuple(String, String, {WIRE_ROWS})') AS stage_input,
stage_input.1 AS stage_model,
stage_input.2 AS stage_session,
(SELECT any(layer_start) FROM llm_pipeline_stages WHERE model = stage_model) AS stage_start,
(SELECT any(layer_end) FROM llm_pipeline_stages WHERE model = stage_model) AS stage_end,
-- Everything before the first input position is already in the cache. Prefill sends
-- position 0, so the range is empty and nothing is read.
(SELECT min(row.3) FROM (SELECT arrayJoin(stage_input.3) AS row)) AS stage_first_pos,
{self.hyper()},
r AS
(
    SELECT kind, layer, pos AS t, pos, token, x, v, toUInt32(0) AS lim
    FROM
    (
        SELECT 'x' AS kind, toInt32(stage_start) AS layer, i.pos AS pos, i.token AS token,
               arrayMap(e -> toFloat32(e * g_embedding_scale), v.vec) AS x, {EMPTY} AS v
        FROM (SELECT token_id, vec FROM vocab WHERE model = stage_model) AS v
        INNER JOIN
        (
            SELECT row.3 AS pos, row.4 AS token FROM (SELECT arrayJoin(stage_input.3) AS row)
            WHERE row.1 = 'input'
        ) AS i ON v.token_id = i.token
        UNION ALL
        SELECT row.1 AS kind, row.2 AS layer, row.3 AS pos, row.4 AS token,
               llm_unpack_stage_vector(row.5) AS x, llm_unpack_stage_vector(row.6) AS v
        FROM (SELECT arrayJoin(stage_input.3) AS row)
        WHERE row.1 = 'x'
        UNION ALL
        {self._cached_kv()}
    )
    WHERE throwIf(
        stage_start >= stage_end OR stage_end > g_n_layer
        OR (kind = 'x' AND layer != stage_start)
        OR (kind = 'kv' AND (layer < stage_start OR layer >= stage_end)),
        'Stage request does not match the loaded layer range'
    ) = 0
    UNION ALL
    {step}
)
SELECT
(
    -- The rows to persist, for the writer handler, and the rows to hand back to the coordinator.
    toJSONString(groupArrayIf((
        llm_kv_key(stage_model, stage_session, layer, pos), layer, pos,
        llm_pack_stage_vector(x), llm_pack_stage_vector(v)
    ), kind = 'new_kv')),
    toJSONString(groupArrayIf((
        kind, layer, pos, token, llm_pack_stage_vector(x), llm_pack_stage_vector(v)
    ), kind = 'tok' OR (kind = 'x' AND layer = stage_end AND stage_end < g_n_layer)))
)
FROM r
SETTINGS max_recursive_cte_evaluation_depth = {MAX_LAYERS + 2}"""


def coordinator_sql() -> str:
    # The singleton arrayJoin materializes the reply before the state update reads it repeatedly.
    return f"""WITH RECURSIVE
    llm_tokenize(staged_model_, staged_prompt_) AS prompt_ids,
    least(toUInt32(staged_limit_), 256) AS token_limit,
    if(throwIf(staged_count_ < 1 OR staged_count_ > {MAX_LAYERS}, 'Invalid stage count') = 0,
        toUInt32(staged_count_), toUInt32(0)) AS stage_count,
    (SELECT any(stop) FROM models WHERE model = staged_model_) AS stop_tokens,
    generation AS
    (
        -- The session id is drawn once, in the anchor, and carried: the recursive step must
        -- never draw a new one or the stages would address different cache rows.
        SELECT
            toUInt32(0) AS stage,
            replaceAll(toString(generateUUIDv4()), '-', '') AS session,
            arrayMap((p, id) -> ('input', toInt32(0), toUInt32(p - 1), id, '', ''),
                     arrayEnumerate(prompt_ids), prompt_ids) AS activations,
            CAST([] AS Array(UInt32)) AS tokens,
            toUInt8(empty(prompt_ids) OR token_limit = 0) AS done
        UNION ALL
        SELECT
            toUInt32(if(last_stage, 0, s.stage + 1)) AS stage,
            s.session AS session,
            if(last_stage, [('input', toInt32(0), prediction.3, prediction.4, '', '')],
                arrayFilter(row -> row.1 = 'x', response)) AS activations,
            if(last_stage AND NOT has(stop_tokens, prediction.4), arrayPushBack(s.tokens, prediction.4),
               s.tokens) AS tokens,
            toUInt8(last_stage AND (has(stop_tokens, prediction.4) OR length(s.tokens) + 1 >= token_limit)) AS done
        FROM
        (
            SELECT *, arrayFirst(row -> row.1 = 'tok', response) AS prediction
            FROM
            (
                SELECT g.stage AS stage, g.session AS session, g.tokens AS tokens,
                       length(g.activations) AS input_count, g.stage + 1 = stage_count AS last_stage,
                       arrayJoin([JSONExtract(llm_dispatch_stage(g.stage, toJSONString((
                           staged_model_, g.session, g.activations
                       ))), '{WIRE_ROWS}')]) AS response
                FROM generation AS g WHERE NOT g.done
            )
        ) AS s
        WHERE throwIf(
            if(last_stage, countEqual(arrayMap(row -> row.1, response), 'tok') != 1,
               countEqual(arrayMap(row -> row.1, response), 'x') != input_count),
            'Stage response did not contain the expected output rows'
        ) = 0
    )
-- The drop reads the finished row, so it runs after the last stage request. Its result has to
-- reach the output or column pruning removes the call: length('') is 0, so the slice is a no-op.
SELECT arraySlice(tokens, 1, length(tokens) + length(llm_drop_kv_session(session)))
FROM generation WHERE done
SETTINGS max_recursive_cte_evaluation_depth = {MAX_LAYERS * 256 + 1},
         short_circuit_function_evaluation = 'force_enable'"""


def kv_cache_sql() -> str:
    """The shared KV cache table and the key function. Run on every stage, against a server:
    KeeperMap needs Keeper, so `clickhouse local` cannot create it."""
    return (
        "-- Generated by clickhouse-llm staged-functions. Run on every stage, against a server.\n"
        f"CREATE TABLE IF NOT EXISTS {KV_TABLE}\n"
        "(\n"
        "    key   String,\n"
        "    layer Int32,\n"
        "    pos   UInt32,\n"
        "    x     Array(Float32),  -- K\n"
        "    v     Array(Float32)\n"
        ")\n"
        f"ENGINE = KeeperMap('{KV_KEEPER_PATH}') PRIMARY KEY key;\n"
        "CREATE OR REPLACE FUNCTION llm_kv_key AS (kv_model_, kv_session_, kv_layer_, kv_pos_) ->\n"
        "    concat(kv_model_, '\\t', kv_session_, '\\t', toString(kv_layer_), '\\t', toString(kv_pos_));\n"
    )


def functions_sql() -> str:
    return (
        "-- Generated by clickhouse-llm staged-functions. Install on all stages.\n"
        "CREATE OR REPLACE FUNCTION llm_pack_stage_vector AS (vector_) ->\n"
        "    base64Encode(right(formatRowNoNewline('RowBinary', vector_), 4 * length(vector_)));\n"
        "CREATE OR REPLACE FUNCTION llm_unpack_stage_vector AS (bytes_) ->\n"
        "    reinterpret(base64Decode(bytes_), 'Array(Float32)');\n"
        "CREATE OR REPLACE FUNCTION llm_forward_stage AS (decode_stage_request_) -> (\n"
        f"{StageSQL().forward()}\n);\n"
        "CREATE OR REPLACE FUNCTION llm_generate_staged AS "
        "(staged_model_, staged_prompt_, staged_limit_, staged_count_) -> (\n"
        f"{coordinator_sql()}\n);\n"
    )
