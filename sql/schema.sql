-- The tables the model runs from, and the SQL functions that run it.
-- Every table is partitioned by model: a model is loaded, compacted (OPTIMIZE ...
-- PARTITION FINAL) and dropped (ALTER TABLE ... DROP PARTITION) on its own. The tables are written once, so parts
-- replaced by a merge are removed right away (old_parts_lifetime, cleanup_delay_period).
-- Run this file on an empty data directory, then fill the tables with `clickhouse-llm load`.
-- Every table carries `model` so several models can live side by side.

-- Input embedding, one row per token.
CREATE TABLE IF NOT EXISTS vocab
(
    model      LowCardinality(String),
    token_id   UInt32,
    text       String,
    token_type UInt8,
    vec        Array(Float32)
)
ENGINE = MergeTree PARTITION BY model ORDER BY (model, token_id)
SETTINGS old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- One row per model: its hyperparameters, and what its tokenizer and chat template need besides
-- vocab and merges. Every function reads the model's row, so one database holds several models.
-- pre_digits: matches split off first, one word each; pre_words: the pre-tokenizer regex (RE2, so
-- \s+(?!\S) is applied afterwards: lookahead_newline says whether a run with \r or \n takes part).
-- A chat turn is turn_start || role || role_end || content || turn_end; generation opens the answer.
CREATE TABLE IF NOT EXISTS models
(
    model             LowCardinality(String),
    arch              String,
    n_layer           UInt32,
    n_head            UInt32,
    n_head_kv         UInt32,
    head_dim          UInt32,
    rope_base         Float64,
    rope_neox         UInt8,   -- rotate (i, i + head_dim/2) instead of adjacent pairs (Qwen3)
    rms_eps           Float64,
    attn_scale        Float64,
    embedding_scale   Float64,
    residual_scale    Float64,
    logit_scale       Float64, -- logits are divided by this
    n_expert_used     UInt32,  -- 1 for a dense FFN: one expert with a zero router key
    stop              Array(UInt32),
    pre_digits        String,
    pre_words         String,
    lookahead_newline UInt8,
    turn_start        String,
    role_end          String,
    turn_end          String,
    generation        String,
    system_default    String,  -- the system message when there is none ('' for no system turn)
    strip_think       UInt8    -- assistant messages keep only the text after </think> (Qwen3)
)
ENGINE = MergeTree PARTITION BY model ORDER BY model
SETTINGS old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- BPE merges of the tokenizer: the pair (left, right) becomes left || right. Lower rank merges first;
-- rank starts at 1, so that 0 (the default of a LEFT JOIN) means "no merge".
CREATE TABLE IF NOT EXISTS merges
(
    model LowCardinality(String),
    left  String,
    right String,
    rank  UInt32
)
ENGINE = MergeTree PARTITION BY model ORDER BY (model, left, right)
SETTINGS old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- Output projection (copied from vocab when the model ties embeddings).
CREATE TABLE IF NOT EXISTS unembed
(
    model    LowCardinality(String),
    token_id UInt32,
    vec      Array(Float32)
)
ENGINE = MergeTree PARTITION BY model ORDER BY (model, token_id)
SETTINGS old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- Attention projections (attn_q, attn_k, attn_v, attn_output); one row per output dimension.
CREATE TABLE IF NOT EXISTS weights
(
    model  LowCardinality(String),
    tensor LowCardinality(String),
    layer  Int32,
    expert UInt16,                         -- 0 for non-MoE tensors
    row_id UInt32,
    vec    Array(Float32)
)
ENGINE = MergeTree PARTITION BY model ORDER BY (model, tensor, layer, expert, row_id)
SETTINGS old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- One row per FFN neuron: the key/value view of SwiGLU.
--   out = Σ_i silu(gate_i · h) * (up_i · h) * value_i
-- value_i is column i of ffn_down(_exps): what neuron i writes to the residual stream.
CREATE TABLE IF NOT EXISTS ffn_neurons
(
    model     LowCardinality(String),
    layer     Int32,
    expert    UInt16,
    neuron_id UInt32,
    gate      Array(Float32),
    up        Array(Float32),
    value     Array(Float32)
)
ENGINE = MergeTree PARTITION BY model ORDER BY (model, layer, expert, neuron_id)
-- small fixed granules so that selecting a few experts reads only their rows
-- (adaptive granularity would make ~800-row granules that straddle experts)
SETTINGS index_granularity = 32, index_granularity_bytes = 0, old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- 1-D tensors: normalisation weights (attn_norm, ffn_norm, output_norm) and biases.
CREATE TABLE IF NOT EXISTS vectors
(
    model LowCardinality(String),
    kind  LowCardinality(String),         -- e.g. attn_norm, ffn_norm, output_norm, attn_q.bias
    layer Int32,                          -- -1 outside blocks
    vec   Array(Float32)
)
ENGINE = MergeTree PARTITION BY model ORDER BY (model, kind, layer)
SETTINGS old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- MoE router: one key per expert; router logit = key · h. A dense FFN has one expert with a zero key.
CREATE TABLE IF NOT EXISTS router
(
    model  LowCardinality(String),
    layer  Int32,
    expert UInt16,
    key    Array(Float32)
)
ENGINE = MergeTree PARTITION BY model ORDER BY (model, layer, expert)
SETTINGS index_granularity = 32, index_granularity_bytes = 0, old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;

-- The functions, all SQL user-defined functions: nothing runs outside ClickHouse. None depends on
-- a model: each reads the model's row of models, and its weights, vocab and merges, by the model name.
--   llm_tokenize(model, text)            text -> token ids: special tokens, the pre-tokenizer regex,
--                                        then the BPE merges as a recursive SELECT
--   llm_detokenize(model, tokens)        token ids -> text
--   llm_apply_template(model, messages)  an OpenAI-style JSON message list -> the prompt
--   llm_chat(model, question)            one user message -> the prompt
--   llm_generate(model, prompt, n)       up to n token ids for a prompt, greedily, stopping at a stop
--                                        token: the whole generation is one recursive SELECT
--   queryLLM(model, question)            the answer, up to 32 tokens
-- The model name must be a constant.
--
-- These statements are generated by `clickhouse-llm functions` and must not be edited by hand.

CREATE OR REPLACE FUNCTION llm_tokenize AS (llm_model_, llm_text_) -> (
WITH RECURSIVE
(SELECT if(count() = 0, '[^\\s\\S]', arrayStringConcat(arrayMap(t -> regexpQuoteMeta(t), arraySort(t -> (-length(t), t), groupArray(text))), '|')) FROM vocab WHERE model = llm_model_ AND token_type IN (3, 4)) AS tk_special,
(SELECT any(pre_words) FROM models WHERE model = llm_model_) AS tk_words,
(SELECT any(pre_digits) FROM models WHERE model = llm_model_) AS tk_digits,
(SELECT any(lookahead_newline) FROM models WHERE model = llm_model_) AS tk_newline,
'^[\x09\x0A\x0B\x0C\x0D \xC2\x85\xC2\xA0\xE1\x9A\x80\xE2\x80\x80\xE2\x80\x81\xE2\x80\x82\xE2\x80\x83\xE2\x80\x84\xE2\x80\x85\xE2\x80\x86\xE2\x80\x87\xE2\x80\x88\xE2\x80\x89\xE2\x80\x8A\xE2\x80\xA8\xE2\x80\xA9\xE2\x80\xAF\xE2\x81\x9F\xE3\x80\x80]{2,}$' AS tk_long_ws,
['\xC4\x80', '\xC4\x81', '\xC4\x82', '\xC4\x83', '\xC4\x84', '\xC4\x85', '\xC4\x86', '\xC4\x87', '\xC4\x88', '\xC4\x89', '\xC4\x8A', '\xC4\x8B', '\xC4\x8C', '\xC4\x8D', '\xC4\x8E', '\xC4\x8F', '\xC4\x90', '\xC4\x91', '\xC4\x92', '\xC4\x93', '\xC4\x94', '\xC4\x95', '\xC4\x96', '\xC4\x97', '\xC4\x98', '\xC4\x99', '\xC4\x9A', '\xC4\x9B', '\xC4\x9C', '\xC4\x9D', '\xC4\x9E', '\xC4\x9F', '\xC4\xA0', '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\', ']', '^', '_', '`', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '~', '\xC4\xA1', '\xC4\xA2', '\xC4\xA3', '\xC4\xA4', '\xC4\xA5', '\xC4\xA6', '\xC4\xA7', '\xC4\xA8', '\xC4\xA9', '\xC4\xAA', '\xC4\xAB', '\xC4\xAC', '\xC4\xAD', '\xC4\xAE', '\xC4\xAF', '\xC4\xB0', '\xC4\xB1', '\xC4\xB2', '\xC4\xB3', '\xC4\xB4', '\xC4\xB5', '\xC4\xB6', '\xC4\xB7', '\xC4\xB8', '\xC4\xB9', '\xC4\xBA', '\xC4\xBB', '\xC4\xBC', '\xC4\xBD', '\xC4\xBE', '\xC4\xBF', '\xC5\x80', '\xC5\x81', '\xC5\x82', '\xC2\xA1', '\xC2\xA2', '\xC2\xA3', '\xC2\xA4', '\xC2\xA5', '\xC2\xA6', '\xC2\xA7', '\xC2\xA8', '\xC2\xA9', '\xC2\xAA', '\xC2\xAB', '\xC2\xAC', '\xC5\x83', '\xC2\xAE', '\xC2\xAF', '\xC2\xB0', '\xC2\xB1', '\xC2\xB2', '\xC2\xB3', '\xC2\xB4', '\xC2\xB5', '\xC2\xB6', '\xC2\xB7', '\xC2\xB8', '\xC2\xB9', '\xC2\xBA', '\xC2\xBB', '\xC2\xBC', '\xC2\xBD', '\xC2\xBE', '\xC2\xBF', '\xC3\x80', '\xC3\x81', '\xC3\x82', '\xC3\x83', '\xC3\x84', '\xC3\x85', '\xC3\x86', '\xC3\x87', '\xC3\x88', '\xC3\x89', '\xC3\x8A', '\xC3\x8B', '\xC3\x8C', '\xC3\x8D', '\xC3\x8E', '\xC3\x8F', '\xC3\x90', '\xC3\x91', '\xC3\x92', '\xC3\x93', '\xC3\x94', '\xC3\x95', '\xC3\x96', '\xC3\x97', '\xC3\x98', '\xC3\x99', '\xC3\x9A', '\xC3\x9B', '\xC3\x9C', '\xC3\x9D', '\xC3\x9E', '\xC3\x9F', '\xC3\xA0', '\xC3\xA1', '\xC3\xA2', '\xC3\xA3', '\xC3\xA4', '\xC3\xA5', '\xC3\xA6', '\xC3\xA7', '\xC3\xA8', '\xC3\xA9', '\xC3\xAA', '\xC3\xAB', '\xC3\xAC', '\xC3\xAD', '\xC3\xAE', '\xC3\xAF', '\xC3\xB0', '\xC3\xB1', '\xC3\xB2', '\xC3\xB3', '\xC3\xB4', '\xC3\xB5', '\xC3\xB6', '\xC3\xB7', '\xC3\xB8', '\xC3\xB9', '\xC3\xBA', '\xC3\xBB', '\xC3\xBC', '\xC3\xBD', '\xC3\xBE', '\xC3\xBF'] AS tk_bytes,
tk_words AS
(
    SELECT toUInt32(k) AS w, ws[k] AS word FROM (SELECT arrayFlatten(arrayMap(p_ -> if(p_.2 = 1, [p_], arrayMap(w_ -> (w_, toUInt8(0)), arrayFlatten(arrayMap(q_ -> if(q_.2 = 1, [q_.1], arrayMap(a_ -> arrayFlatten(arrayMap(i -> if(i < length(a_) AND (match(a_[i], tk_long_ws) AND (tk_newline = 1 OR NOT match(a_[i], '[\r\n]'))), [substringUTF8(a_[i], 1, lengthUTF8(a_[i]) - 1)], if(i > 1 AND (match(a_[i - 1], tk_long_ws) AND (tk_newline = 1 OR NOT match(a_[i - 1], '[\r\n]'))), extractAll(substringUTF8(a_[i - 1], lengthUTF8(a_[i - 1]), 1) || a_[i], tk_words), [a_[i]])), arrayEnumerate(a_))), [extractAll(q_.1, tk_words)])[1]), arrayMap(md_ -> arrayMap(partsd_ -> arrayFilter(xd_ -> xd_.1 != '', arrayFlatten(arrayMap(id_ -> if(id_ <= length(md_), [(partsd_[id_], toUInt8(0)), (md_[id_], toUInt8(1))], [(partsd_[id_], toUInt8(0))]), arrayEnumerate(partsd_)))), [splitByRegexp(tk_digits, p_.1)])[1], [extractAll(p_.1, tk_digits)])[1])))), arrayMap(ms_ -> arrayMap(partss_ -> arrayFilter(xs_ -> xs_.1 != '', arrayFlatten(arrayMap(is_ -> if(is_ <= length(ms_), [(partss_[is_], toUInt8(0)), (ms_[is_], toUInt8(1))], [(partss_[is_], toUInt8(0))]), arrayEnumerate(partss_)))), [splitByRegexp(tk_special, [llm_text_][(SELECT throwIf(count() = 0, 'unknown model: not in table models') FROM models WHERE model = llm_model_) + 1])])[1], [extractAll([llm_text_][(SELECT throwIf(count() = 0, 'unknown model: not in table models') FROM models WHERE model = llm_model_) + 1], tk_special)])[1])) AS ws) ARRAY JOIN arrayEnumerate(ws) AS k
),
-- a special token is one symbol; any other word starts as one symbol per byte
tk_bpe AS
(
    SELECT w, if(word.2 = 1, [word.1], arrayMap(i -> tk_bytes[reinterpretAsUInt8(substring(word.1, i, 1)) + 1], range(1, length(word.1) + 1))) AS syms,
           toUInt8(word.2 = 1 OR length(syms) < 2) AS done
    FROM tk_words
    UNION ALL
    -- merge the pair with the lowest rank (the leftmost of equal ones); a word with none is done
    SELECT w, if(p > 0, arrayConcat(arraySlice(syms0, 1, p - 1), [syms0[p] || syms0[p + 1]], arraySlice(syms0, p + 2)), syms0) AS syms,
           toUInt8(p = 0 OR length(syms) < 2) AS done
    FROM
    (
        SELECT pr.w AS w, any(pr.syms) AS syms0,
               if(max(mg.rank) = 0, 0, argMin(pr.k, (if(mg.rank = 0, 4294967295, mg.rank), pr.k))) AS p
        FROM
        (
            SELECT b.w AS w, b.syms AS syms, k, b.syms[k] AS l, b.syms[k + 1] AS r
            FROM tk_bpe AS b ARRAY JOIN arrayEnumerate(arrayPopBack(b.syms)) AS k
            WHERE b.done = 0
        ) AS pr
        LEFT JOIN (SELECT left, right, rank FROM merges WHERE model = llm_model_) AS mg ON mg.left = pr.l AND mg.right = pr.r
        GROUP BY pr.w
    )
)
SELECT arrayMap(x -> x.2, arraySort(groupArray(((b.w, s), v.token_id))))
FROM (SELECT w, s, syms[s] AS sym FROM tk_bpe ARRAY JOIN arrayEnumerate(syms) AS s WHERE done = 1) AS b
INNER JOIN (SELECT token_id, text FROM vocab WHERE model = llm_model_) AS v ON v.text = b.sym
);

CREATE OR REPLACE FUNCTION llm_detokenize AS (llm_model_, llm_tokens_) -> (
SELECT arrayStringConcat(arrayMap(x -> x.2, arraySort(groupArray((t.i, if(v.token_type IN (3, 4), v.text, arrayStringConcat(arrayMap(c -> char(indexOf(['\xC4\x80', '\xC4\x81', '\xC4\x82', '\xC4\x83', '\xC4\x84', '\xC4\x85', '\xC4\x86', '\xC4\x87', '\xC4\x88', '\xC4\x89', '\xC4\x8A', '\xC4\x8B', '\xC4\x8C', '\xC4\x8D', '\xC4\x8E', '\xC4\x8F', '\xC4\x90', '\xC4\x91', '\xC4\x92', '\xC4\x93', '\xC4\x94', '\xC4\x95', '\xC4\x96', '\xC4\x97', '\xC4\x98', '\xC4\x99', '\xC4\x9A', '\xC4\x9B', '\xC4\x9C', '\xC4\x9D', '\xC4\x9E', '\xC4\x9F', '\xC4\xA0', '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\', ']', '^', '_', '`', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '~', '\xC4\xA1', '\xC4\xA2', '\xC4\xA3', '\xC4\xA4', '\xC4\xA5', '\xC4\xA6', '\xC4\xA7', '\xC4\xA8', '\xC4\xA9', '\xC4\xAA', '\xC4\xAB', '\xC4\xAC', '\xC4\xAD', '\xC4\xAE', '\xC4\xAF', '\xC4\xB0', '\xC4\xB1', '\xC4\xB2', '\xC4\xB3', '\xC4\xB4', '\xC4\xB5', '\xC4\xB6', '\xC4\xB7', '\xC4\xB8', '\xC4\xB9', '\xC4\xBA', '\xC4\xBB', '\xC4\xBC', '\xC4\xBD', '\xC4\xBE', '\xC4\xBF', '\xC5\x80', '\xC5\x81', '\xC5\x82', '\xC2\xA1', '\xC2\xA2', '\xC2\xA3', '\xC2\xA4', '\xC2\xA5', '\xC2\xA6', '\xC2\xA7', '\xC2\xA8', '\xC2\xA9', '\xC2\xAA', '\xC2\xAB', '\xC2\xAC', '\xC5\x83', '\xC2\xAE', '\xC2\xAF', '\xC2\xB0', '\xC2\xB1', '\xC2\xB2', '\xC2\xB3', '\xC2\xB4', '\xC2\xB5', '\xC2\xB6', '\xC2\xB7', '\xC2\xB8', '\xC2\xB9', '\xC2\xBA', '\xC2\xBB', '\xC2\xBC', '\xC2\xBD', '\xC2\xBE', '\xC2\xBF', '\xC3\x80', '\xC3\x81', '\xC3\x82', '\xC3\x83', '\xC3\x84', '\xC3\x85', '\xC3\x86', '\xC3\x87', '\xC3\x88', '\xC3\x89', '\xC3\x8A', '\xC3\x8B', '\xC3\x8C', '\xC3\x8D', '\xC3\x8E', '\xC3\x8F', '\xC3\x90', '\xC3\x91', '\xC3\x92', '\xC3\x93', '\xC3\x94', '\xC3\x95', '\xC3\x96', '\xC3\x97', '\xC3\x98', '\xC3\x99', '\xC3\x9A', '\xC3\x9B', '\xC3\x9C', '\xC3\x9D', '\xC3\x9E', '\xC3\x9F', '\xC3\xA0', '\xC3\xA1', '\xC3\xA2', '\xC3\xA3', '\xC3\xA4', '\xC3\xA5', '\xC3\xA6', '\xC3\xA7', '\xC3\xA8', '\xC3\xA9', '\xC3\xAA', '\xC3\xAB', '\xC3\xAC', '\xC3\xAD', '\xC3\xAE', '\xC3\xAF', '\xC3\xB0', '\xC3\xB1', '\xC3\xB2', '\xC3\xB3', '\xC3\xB4', '\xC3\xB5', '\xC3\xB6', '\xC3\xB7', '\xC3\xB8', '\xC3\xB9', '\xC3\xBA', '\xC3\xBB', '\xC3\xBC', '\xC3\xBD', '\xC3\xBE', '\xC3\xBF'], c) - 1), extractAll(v.text, '(?s).')))))))))
FROM (SELECT i, toks_[i] AS id FROM (SELECT [llm_tokens_][(SELECT throwIf(count() = 0, 'unknown model: not in table models') FROM models WHERE model = llm_model_) + 1] AS toks_) ARRAY JOIN arrayEnumerate(toks_) AS i) AS t
INNER JOIN (SELECT token_id, text, token_type FROM vocab WHERE model = llm_model_) AS v ON v.token_id = t.id
);

CREATE OR REPLACE FUNCTION llm_apply_template AS (llm_model_, llm_messages_) -> arrayMap(c_ -> arrayMap(msgs_ -> if(length(msgs_) > 0 AND msgs_[-1].1 = 'assistant', arrayMap(ms_ -> if((length(ms_) > 0 AND ms_[1].1 = 'system'), c_.1 || 'system' || c_.2 || ms_[1].2 || c_.3, if(c_.5 != '', c_.1 || 'system' || c_.2 || c_.5 || c_.3, '')) || arrayStringConcat(arrayMap((m_, i_) -> if(i_ = 1 AND (length(ms_) > 0 AND ms_[1].1 = 'system'), '', c_.1 || m_.1 || c_.2 || if(c_.6 = 1 AND m_.1 = 'assistant', if(i_ > arrayLastIndex(m_ -> m_.1 = 'user', ms_) AND (i_ = length(ms_) OR (position(m_.2, '</think>') > 0 AND trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n') != '')), '<think>\n' || if(position(m_.2, '</think>') > 0, trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n'), '') || '\n</think>\n\n' || trimLeft(splitByString('</think>', m_.2)[-1], '\n'), if(position(m_.2, '</think>') > 0, trimLeft(splitByString('</think>', m_.2)[-1], '\n'), m_.2)), m_.2) || c_.3), ms_, arrayEnumerate(ms_))) || c_.4, [arrayPopBack(msgs_)])[1] || msgs_[-1].2, arrayMap(ms_ -> if((length(ms_) > 0 AND ms_[1].1 = 'system'), c_.1 || 'system' || c_.2 || ms_[1].2 || c_.3, if(c_.5 != '', c_.1 || 'system' || c_.2 || c_.5 || c_.3, '')) || arrayStringConcat(arrayMap((m_, i_) -> if(i_ = 1 AND (length(ms_) > 0 AND ms_[1].1 = 'system'), '', c_.1 || m_.1 || c_.2 || if(c_.6 = 1 AND m_.1 = 'assistant', if(i_ > arrayLastIndex(m_ -> m_.1 = 'user', ms_) AND (i_ = length(ms_) OR (position(m_.2, '</think>') > 0 AND trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n') != '')), '<think>\n' || if(position(m_.2, '</think>') > 0, trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n'), '') || '\n</think>\n\n' || trimLeft(splitByString('</think>', m_.2)[-1], '\n'), if(position(m_.2, '</think>') > 0, trimLeft(splitByString('</think>', m_.2)[-1], '\n'), m_.2)), m_.2) || c_.3), ms_, arrayEnumerate(ms_))) || c_.4, [msgs_])[1]), [JSONExtract([llm_messages_][(SELECT throwIf(count() = 0, 'unknown model: not in table models') FROM models WHERE model = llm_model_) + 1], 'Array(Tuple(role String, content String))')])[1], [(SELECT any((turn_start, role_end, turn_end, generation, system_default, strip_think)) FROM models WHERE model = llm_model_)])[1];

CREATE OR REPLACE FUNCTION llm_chat AS (llm_model_, llm_question_) -> arrayMap(c_ -> arrayMap(msgs_ -> if(length(msgs_) > 0 AND msgs_[-1].1 = 'assistant', arrayMap(ms_ -> if((length(ms_) > 0 AND ms_[1].1 = 'system'), c_.1 || 'system' || c_.2 || ms_[1].2 || c_.3, if(c_.5 != '', c_.1 || 'system' || c_.2 || c_.5 || c_.3, '')) || arrayStringConcat(arrayMap((m_, i_) -> if(i_ = 1 AND (length(ms_) > 0 AND ms_[1].1 = 'system'), '', c_.1 || m_.1 || c_.2 || if(c_.6 = 1 AND m_.1 = 'assistant', if(i_ > arrayLastIndex(m_ -> m_.1 = 'user', ms_) AND (i_ = length(ms_) OR (position(m_.2, '</think>') > 0 AND trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n') != '')), '<think>\n' || if(position(m_.2, '</think>') > 0, trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n'), '') || '\n</think>\n\n' || trimLeft(splitByString('</think>', m_.2)[-1], '\n'), if(position(m_.2, '</think>') > 0, trimLeft(splitByString('</think>', m_.2)[-1], '\n'), m_.2)), m_.2) || c_.3), ms_, arrayEnumerate(ms_))) || c_.4, [arrayPopBack(msgs_)])[1] || msgs_[-1].2, arrayMap(ms_ -> if((length(ms_) > 0 AND ms_[1].1 = 'system'), c_.1 || 'system' || c_.2 || ms_[1].2 || c_.3, if(c_.5 != '', c_.1 || 'system' || c_.2 || c_.5 || c_.3, '')) || arrayStringConcat(arrayMap((m_, i_) -> if(i_ = 1 AND (length(ms_) > 0 AND ms_[1].1 = 'system'), '', c_.1 || m_.1 || c_.2 || if(c_.6 = 1 AND m_.1 = 'assistant', if(i_ > arrayLastIndex(m_ -> m_.1 = 'user', ms_) AND (i_ = length(ms_) OR (position(m_.2, '</think>') > 0 AND trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n') != '')), '<think>\n' || if(position(m_.2, '</think>') > 0, trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\n'), '') || '\n</think>\n\n' || trimLeft(splitByString('</think>', m_.2)[-1], '\n'), if(position(m_.2, '</think>') > 0, trimLeft(splitByString('</think>', m_.2)[-1], '\n'), m_.2)), m_.2) || c_.3), ms_, arrayEnumerate(ms_))) || c_.4, [msgs_])[1]), [[tuple('user', [llm_question_][(SELECT throwIf(count() = 0, 'unknown model: not in table models') FROM models WHERE model = llm_model_) + 1])]])[1], [(SELECT any((turn_start, role_end, turn_end, generation, system_default, strip_think)) FROM models WHERE model = llm_model_)])[1];

CREATE OR REPLACE FUNCTION llm_generate AS (llm_model_, llm_prompt_, llm_max_tokens_) -> (
WITH RECURSIVE
assumeNotNull((SELECT any(n_layer) FROM models WHERE model = llm_model_)) AS g_n_layer,
assumeNotNull((SELECT any(n_head) FROM models WHERE model = llm_model_)) AS g_n_head,
assumeNotNull((SELECT any(n_head_kv) FROM models WHERE model = llm_model_)) AS g_n_head_kv,
assumeNotNull((SELECT any(head_dim) FROM models WHERE model = llm_model_)) AS g_head_dim,
assumeNotNull((SELECT any(rope_base) FROM models WHERE model = llm_model_)) AS g_rope_base,
assumeNotNull((SELECT any(rope_neox) FROM models WHERE model = llm_model_)) AS g_rope_neox,
assumeNotNull((SELECT any(rms_eps) FROM models WHERE model = llm_model_)) AS g_rms_eps,
assumeNotNull((SELECT any(attn_scale) FROM models WHERE model = llm_model_)) AS g_attn_scale,
assumeNotNull((SELECT any(embedding_scale) FROM models WHERE model = llm_model_)) AS g_embedding_scale,
assumeNotNull((SELECT any(residual_scale) FROM models WHERE model = llm_model_)) AS g_residual_scale,
assumeNotNull((SELECT any(logit_scale) FROM models WHERE model = llm_model_)) AS g_logit_scale,
assumeNotNull((SELECT any(n_expert_used) FROM models WHERE model = llm_model_)) AS g_n_expert_used,
assumeNotNull((SELECT any(stop) FROM models WHERE model = llm_model_)) AS g_stop,
r AS
(
SELECT 'x' AS kind, toInt32(0) AS layer, toUInt32(i.ix) AS t, toUInt32(i.ix) AS pos,
       toUInt32(i.tok) AS token, arrayMap(e -> toFloat32(e * g_embedding_scale), v.vec) AS x,
       CAST([] AS Array(Float32)) AS v, toUInt32(i.n + (least(toUInt32(llm_max_tokens_), 256))) AS lim
FROM
(
    SELECT k - 1 AS ix, toks[k] AS tok, length(toks) AS n  -- not "k - 1 AS k": the alias would replace k in toks[k]
    FROM (SELECT llm_tokenize(llm_model_, llm_prompt_) AS toks)
    ARRAY JOIN arrayEnumerate(toks) AS k
) AS i
INNER JOIN (SELECT token_id, vec FROM vocab WHERE model = llm_model_) AS v ON v.token_id = i.tok
UNION ALL
SELECT o_kind AS kind, toInt32(o_layer) AS layer, toUInt32(o_t) AS t, toUInt32(o_pos) AS pos,
       toUInt32(o_token) AS token, o_x AS x, o_v AS v, toUInt32(o_lim) AS lim
FROM
(
    SELECT o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim FROM
    (
SELECT 'kv' AS o_kind, c.layer AS o_layer, c.t AS o_t, c.pos AS o_pos, c.token AS o_token,
       c.x AS o_x, c.v AS o_v, c.lim AS o_lim
FROM r AS c
CROSS JOIN (SELECT count() AS n FROM r WHERE kind = 'x' HAVING n > 0) AS busy
WHERE c.kind = 'kv'
    )
    UNION ALL
    SELECT o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim FROM
    (
WITH
h1 AS
(
SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.x AS x, arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, s.x)) / length(s.x) + g_rms_eps)) * g), s.x, nw.vec) AS h FROM r AS s CROSS JOIN (SELECT layer, vec FROM vectors WHERE model = llm_model_ AND kind = 'attn_norm' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer)) AS nw WHERE s.kind = 'x' AND s.layer < g_n_layer
),
qkv AS
(
SELECT s.t AS t, any(s.pos) AS pos, any(s.layer) AS layer, any(s.lim) AS lim, any(s.x) AS x, arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArrayIf((w.row_id, dotProduct(w.vec, s.h)), w.tensor = 'attn_q')))) AS q, arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArrayIf((w.row_id, dotProduct(w.vec, s.h)), w.tensor = 'attn_k')))) AS k, arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArrayIf((w.row_id, dotProduct(w.vec, s.h)), w.tensor = 'attn_v')))) AS v
FROM h1 AS s
CROSS JOIN (SELECT tensor, row_id, vec FROM weights WHERE model = llm_model_ AND tensor IN ('attn_q', 'attn_k', 'attn_v') AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer) AND expert = 0) AS w
GROUP BY s.t
),
rot AS
(
SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.x AS x, arrayMap(qq -> arrayMap(i -> toFloat32(qq[i + 1] * cos((toFloat64(s.pos) * pow(g_rope_base, -2 * if(g_rope_neox = 1, (i % g_head_dim) % intDiv(g_head_dim, 2), intDiv((i % g_head_dim), 2)) / g_head_dim))) + if(g_rope_neox = 1, if((i % g_head_dim) < intDiv(g_head_dim, 2), -qq[i + intDiv(g_head_dim, 2) + 1], qq[i - intDiv(g_head_dim, 2) + 1]), if((i % g_head_dim) % 2 = 0, -qq[i + 2], qq[i])) * sin((toFloat64(s.pos) * pow(g_rope_base, -2 * if(g_rope_neox = 1, (i % g_head_dim) % intDiv(g_head_dim, 2), intDiv((i % g_head_dim), 2)) / g_head_dim)))), range(length(qq))), [if(length(qn.vec) > 0, arrayFlatten(arrayMap(hh -> arrayMap(sl -> arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, sl)) / length(sl) + g_rms_eps)) * g), sl, qn.vec), [arraySlice(s.q, hh * g_head_dim + 1, g_head_dim)])[1], range(intDiv(length(s.q), g_head_dim)))), s.q)])[1] AS q, arrayMap(kk -> arrayMap(i -> toFloat32(kk[i + 1] * cos((toFloat64(s.pos) * pow(g_rope_base, -2 * if(g_rope_neox = 1, (i % g_head_dim) % intDiv(g_head_dim, 2), intDiv((i % g_head_dim), 2)) / g_head_dim))) + if(g_rope_neox = 1, if((i % g_head_dim) < intDiv(g_head_dim, 2), -kk[i + intDiv(g_head_dim, 2) + 1], kk[i - intDiv(g_head_dim, 2) + 1]), if((i % g_head_dim) % 2 = 0, -kk[i + 2], kk[i])) * sin((toFloat64(s.pos) * pow(g_rope_base, -2 * if(g_rope_neox = 1, (i % g_head_dim) % intDiv(g_head_dim, 2), intDiv((i % g_head_dim), 2)) / g_head_dim)))), range(length(kk))), [if(length(kn.vec) > 0, arrayFlatten(arrayMap(hh -> arrayMap(sl -> arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, sl)) / length(sl) + g_rms_eps)) * g), sl, kn.vec), [arraySlice(s.k, hh * g_head_dim + 1, g_head_dim)])[1], range(intDiv(length(s.k), g_head_dim)))), s.k)])[1] AS k, s.v AS v FROM qkv AS s
LEFT JOIN (SELECT layer, vec FROM vectors WHERE model = llm_model_ AND kind = 'attn_q_norm' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer)) AS qn ON qn.layer = s.layer
LEFT JOIN (SELECT layer, vec FROM vectors WHERE model = llm_model_ AND kind = 'attn_k_norm' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer)) AS kn ON kn.layer = s.layer
),
att AS
(
SELECT t, pos, layer, lim, x, k, v, arrayFlatten(arrayMap(hh -> arrayMap(sc -> arrayMap(e -> arrayMap(se -> arrayMap(z -> toFloat32(z / se), arrayReduce('sumForEach', arrayMap((wj, vj) -> arrayMap(z -> z * wj, arraySlice(vj, intDiv(hh, intDiv(g_n_head, g_n_head_kv)) * g_head_dim + 1, g_head_dim)), e, Vs))), [arraySum(e)])[1], [arrayMap(mx -> arrayMap(s0 -> exp(s0 - mx), sc), [arrayMax(sc)])[1]])[1], [arrayMap(qh -> arrayMap(kk -> dotProduct(qh, arraySlice(kk, intDiv(hh, intDiv(g_n_head, g_n_head_kv)) * g_head_dim + 1, g_head_dim)) * g_attn_scale, Ks), [arraySlice(q, hh * g_head_dim + 1, g_head_dim)])[1]])[1], range(g_n_head))) AS att
FROM
(
    SELECT new, t, pos, layer, lim, x, q, k, v,
           groupArray(k) OVER w AS Ks, groupArray(v) OVER w AS Vs
    FROM
    (
        SELECT 1 AS new, s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.x AS x, s.q AS q, s.k AS k, s.v AS v
        FROM rot AS s
        UNION ALL
        SELECT 0, toUInt32(0), c.pos, toInt32(0), toUInt32(0), CAST([] AS Array(Float32)), CAST([] AS Array(Float32)), c.x, c.v
        FROM r AS c WHERE c.kind = 'kv' AND c.layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer)
    )
    WINDOW w AS (ORDER BY pos ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
)
WHERE new = 1
),
x1 AS
(
SELECT s.t AS t, any(s.pos) AS pos, any(s.layer) AS layer, any(s.lim) AS lim, any(s.k) AS k, any(s.v) AS v, arrayMap((a, b) -> toFloat32(a + g_residual_scale * b), any(s.x), arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArray((w.row_id, dotProduct(w.vec, s.att))))))) AS x
FROM att AS s
CROSS JOIN (SELECT tensor, row_id, vec FROM weights WHERE model = llm_model_ AND tensor IN ('attn_output') AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer) AND expert = 0) AS w
GROUP BY s.t
),
h2 AS
(
SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.k AS k, s.v AS v, s.x AS x, arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, s.x)) / length(s.x) + g_rms_eps)) * g), s.x, nw.vec) AS h FROM x1 AS s CROSS JOIN (SELECT layer, vec FROM vectors WHERE model = llm_model_ AND kind = 'ffn_norm' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer)) AS nw
),
routed AS
(
SELECT t, pos, layer, lim, k, v, x, h, expert, e / sum(e) OVER (PARTITION BY t) AS w
FROM
(
    SELECT t, pos, layer, lim, k, v, x, h, expert, exp(logit - max(logit) OVER (PARTITION BY t)) AS e
    FROM
    (
        SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.k AS k, s.v AS v, s.x AS x, s.h AS h, ro.expert AS expert, dotProduct(ro.key, s.h) AS logit
        FROM h2 AS s
        CROSS JOIN (SELECT expert, key FROM router WHERE model = llm_model_ AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer)) AS ro
        ORDER BY t, logit DESC
        LIMIT g_n_expert_used BY t
    )
)
),
ff AS
(
SELECT t, any(pos) AS pos, any(layer) AS layer, any(lim) AS lim, any(k) AS k, any(v) AS v, any(x) AS x,
       sumForEach(arrayMap(z -> z * c, value)) AS out
FROM
(
    SELECT wt.t AS t, wt.pos AS pos, wt.layer AS layer, wt.lim AS lim, wt.k AS k, wt.v AS v, wt.x AS x,
           n.value AS value, dotProduct(n.gate, wt.h) AS gs,
           wt.w * (gs / (1 + exp(-gs))) * dotProduct(n.up, wt.h) AS c
    FROM (SELECT expert, gate, up, value FROM ffn_neurons WHERE model = llm_model_ AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < g_n_layer)) AS n
    INNER JOIN routed AS wt ON wt.expert = n.expert
)
GROUP BY t
)
SELECT kd AS o_kind, if(kd = 'kv', layer, layer + 1) AS o_layer, t AS o_t, pos AS o_pos, 0 AS o_token,
       if(kd = 'kv', k, x2) AS o_x, if(kd = 'kv', v, CAST([] AS Array(Float32))) AS o_v, lim AS o_lim
FROM (SELECT f.t AS t, f.pos AS pos, f.layer AS layer, f.lim AS lim, f.k AS k, f.v AS v, arrayMap((a, b) -> toFloat32(a + g_residual_scale * b), f.x, f.out) AS x2 FROM ff AS f)
ARRAY JOIN ['kv', 'x'] AS kd
    )
    UNION ALL
    SELECT o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim FROM
    (
WITH
f AS
(
SELECT s.t AS t, s.pos AS pos, s.lim AS lim, arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, s.x)) / length(s.x) + g_rms_eps)) * g), s.x, nw.vec) AS h, toUInt8(1) AS one FROM r AS s CROSS JOIN (SELECT layer, vec FROM vectors WHERE model = llm_model_ AND kind = 'output_norm' AND layer IN (-1)) AS nw WHERE s.kind = 'x' AND s.layer = g_n_layer
),
lg AS
(
SELECT f.t AS t, any(f.pos) AS pos, any(f.lim) AS lim,
       argMax(u.token_id, dotProduct(u.vec, f.h)) AS next,
       arrayMap(p -> toFloat32(p.2 / g_logit_scale), arraySort(groupArray((u.token_id, dotProduct(u.vec, f.h))))) AS logits
FROM (SELECT token_id, vec, toUInt8(1) AS one FROM unembed WHERE model = llm_model_) AS u
INNER JOIN f ON f.one = u.one
GROUP BY f.t
),
nx AS
(
SELECT g.t AS t, g.pos AS pos, g.lim AS lim, g.next AS next, g.logits AS logits, g.t = max(g.t) OVER () AND g.pos + 1 < g.lim AND NOT has(g_stop, g.next) AS more FROM lg AS g
)
SELECT kd AS o_kind, if(kd = 'tok', g_n_layer, 0) AS o_layer, if(kd = 'tok', g.t, 0) AS o_t, g.pos + 1 AS o_pos,
       if(kd = 'tok', g.next, 0) AS o_token,
       if(kd = 'tok', g.logits, arrayMap(e -> toFloat32(e * g_embedding_scale), v.vec)) AS o_x,
       CAST([] AS Array(Float32)) AS o_v, g.lim AS o_lim
FROM (SELECT token_id, vec FROM vocab WHERE model = llm_model_) AS v
INNER JOIN nx AS g ON g.next = v.token_id
ARRAY JOIN if(g.more, ['tok', 'x'], ['tok']) AS kd
    )
)
)
SELECT arrayMap(p -> p.2, arraySort(groupArray((r.pos, r.token)))) FROM r WHERE r.kind = 'tok' AND r.pos >= r.lim - (least(toUInt32(llm_max_tokens_), 256)) AND r.pos < r.lim AND NOT has(g_stop, r.token)
SETTINGS max_recursive_cte_evaluation_depth = 33163
);

CREATE OR REPLACE FUNCTION queryLLM AS (llm_model_, llm_question_) -> llm_detokenize(llm_model_, llm_generate(llm_model_, llm_chat(llm_model_, llm_question_), 32));

