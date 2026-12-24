# clickhouse-llm

## Purpose

This project runs a large language model (LLM) inside a single ClickHouse `SELECT`.
The weights are stored in ordinary ClickHouse tables, and the whole generation loop is one SQL function built on a recursive CTE.
The tokenizer and the chat template are SQL functions too, so nothing runs outside ClickHouse.
One database holds several models, and the first argument of `queryLLM` picks one.
The answers match llama.cpp's greedy output token for token.

```sql
SELECT queryLLM('qwen3-30b-a3b', 'What is the capital of Japan?')
```

```
The capital of Japan is **Tokyo**.
```

It is an experiment in expressing inference as SQL, and that answer takes about 6 minutes on a Linux machine with 30 GB of RAM.
Two blog posts explain how it works:
[I asked ClickHouse for the capital of Japan](https://knoguchi.github.io/2026/12/06/i-asked-clickhouse-for-the-capital-of-japan/)
and [Qwen3 30B-A3B in one ClickHouse SELECT, tokenizer included](https://knoguchi.github.io/2026/12/08/qwen3-30b-in-one-clickhouse-select/).

| Path | Contents |
|---|---|
| `sql/schema.sql` | The tables and the functions: `llm_tokenize`, `llm_detokenize`, `llm_chat`, `llm_apply_template`, `llm_generate` and `queryLLM` |
| `config/` | ClickHouse server config and the OpenAI-compatible HTTP handler |
| `clickhouse_llm/` | The Python loader that fills the tables from a GGUF file, and the generator of the functions in `sql/schema.sql` |

## Installation

You need these tools.

- ClickHouse, tested with 26.11
- [uv](https://docs.astral.sh/uv/) for the loader

Download the GGUF files of the models you want into `models/`.

| Model | GGUF file | Tables |
|---|---|---:|
| Qwen3 30B-A3B | `Qwen3-30B-A3B-Q8_0.gguf` from [Qwen/Qwen3-30B-A3B-GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) | 77 GB |
| Qwen3 0.6B | `Qwen3-0.6B-Q8_0.gguf` from [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) | 2.0 GB |
| Granite 3.1 1B-A400M | `granite-3.1-1b-a400m-instruct-Q8_0.gguf` from [lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF](https://huggingface.co/lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF) | 3.7 GB |

Run all commands from the repository root. Create the tables and functions in a new data directory.

```bash
clickhouse local --path data/llm --queries-file sql/schema.sql
```

<details>
<summary>Upgrading an existing database with an EmbeddedRocksDB models table</summary>

Running `schema.sql` again leaves existing tables unchanged. Before switching to a build without RocksDB,
stop other writers and run the following SQL once in the existing database with the old binary.
This copies only the metadata. The weights stay in place.

```sql
CREATE TABLE models_new AS models
ENGINE = MergeTree PARTITION BY model ORDER BY model
SETTINGS old_parts_lifetime = 1, cleanup_delay_period = 1, cleanup_delay_period_random_add = 0;
INSERT INTO models_new SELECT * FROM models;
EXCHANGE TABLES models AND models_new;
DROP TABLE models_new SYNC;
```

</details>

Load each model under a name of your choice, which is the first argument of `queryLLM`.
The loader fills the tables from the GGUF file (the weights, the vocabulary and the tokenizer's BPE merges) and then merges each table into one part.
Qwen3 30B-A3B takes about half an hour, the small models about a minute.

```bash
uv run clickhouse-llm load models/Qwen3-30B-A3B-Q8_0.gguf --db data/llm --model qwen3-30b-a3b
uv run clickhouse-llm load models/Qwen3-0.6B-Q8_0.gguf --db data/llm --model qwen3-0.6b
uv run clickhouse-llm load models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --db data/llm --model granite
```

## Running

Start ClickHouse. It listens on 127.0.0.1, with the native protocol on port 19000 and HTTP on port 18123.

```bash
clickhouse server --config-file=config/config.xml
```

In another terminal, ask a question with `clickhouse client`.

```bash
clickhouse client --port 19000
```

```sql
SELECT queryLLM('qwen3-30b-a3b', 'What is the capital of Japan?')
FORMAT TSVRaw
```

```
The capital of Japan is **Tokyo**.

1 row in set. Elapsed: 360.184 sec. Processed 22.97 million rows, 202.92 GB (63.78 thousand rows/s., 563.39 MB/s.)
Peak memory usage: 506.40 MiB.
```

`llm_generate('qwen3-30b-a3b', prompt, max_tokens)` returns the generated token IDs for a prompt you have already formatted, up to 256 tokens.
`llm_chat('qwen3-30b-a3b', question)` formats a question with the chat template, and `llm_tokenize` and `llm_detokenize` convert text to token IDs and back.
The arguments must be constants, so `queryLLM` cannot take a different question or model for each row of a table.

The same server answers an OpenAI-compatible API. Streaming is not supported.

```bash
curl -s http://127.0.0.1:18123/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "qwen3-30b-a3b", "messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32}'
```

`GET /v1/models` lists the loaded models.

To compare with llama.cpp, start `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) and ask it with greedy decoding. The `content` should be the same text, and `timings` shows how long llama.cpp took. For Qwen3, turn thinking off as the SQL chat template does.

```bash
llama-server -m models/Qwen3-30B-A3B-Q8_0.gguf --host 127.0.0.1 --port 18731
curl -s http://127.0.0.1:18731/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'
```

Without a server, `clickhouse local` can run the same query while the database is not open elsewhere.

```bash
clickhouse local --path data/llm --format TSVRaw --query "SELECT queryLLM('qwen3-30b-a3b', 'What is the capital of Japan?')"
```

## Generation with `tensor_run`

`llm_generate_tensor` takes the same arguments as `llm_generate` and is over 100 times faster per token.
One iteration of its recursive CTE makes one token: the function `tensor_run` computes all layers at once, and the KV cache is a value in the row that the recursion passes on.
The model is data, a graph in the table `graphs` and its weights in a table of its own, so ClickHouse knows nothing about it.
The weights stay in a cache of the server, which takes 1.3 GB of memory for Granite.

It needs a ClickHouse built from the [`tensor-type` branch](https://github.com/knoguchi/ClickHouse/tree/tensor-type), which adds `tensor_run`, and supports the `granitemoe` architecture.
After `clickhouse-llm load`, add the functions and load the graph and the weights.

```bash
clickhouse local --path data/llm --queries-file sql/tensor.sql
uv run clickhouse-llm load-tensors models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --db data/llm --model granite
```

The matrices are rounded to `Int8`, with a scale for each output, which can change the answer.
With `--weights float32`, the tokens are the same as those of `llm_generate`.

`llm_generate_q8` uses the Q8_0 weights of the GGUF file unchanged. They have their own table, so both functions can be used side by side.

```bash
uv run clickhouse-llm load-tensors models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --db data/llm --model granite --weights q8_0
```

```sql
SELECT llm_detokenize('granite', llm_generate_tensor('granite', llm_chat('granite', 'What is the capital of Japan?'), 32));
SELECT llm_detokenize('granite', llm_generate_q8('granite', llm_chat('granite', 'What is the capital of Japan?'), 32));
```

Granite 3.1 1B-A400M on the same Linux machine, with a prompt of 50 tokens:

| | `llm_generate` | `llm_generate_tensor` |
|---|---:|---:|
| First token, tokenizer included | 30 s | 0.9 s |
| Each further token | 3.5 s | 0.03 s |

The first query after a start of the server also loads the weights, which takes about 1.5 s.

## Distributed generation

Install ClickHouse and `uv` for cluster setup. Download the Granite 3.1 1B-A400M Q8_0 GGUF listed
under Installation into `models/`, then run from the repository root:

```bash
scripts/setup_cluster.sh models/granite-3.1-1b-a400m-instruct-Q8_0.gguf
scripts/demo_granite.sh "What is the capital of Japan?" 8
```

Setup starts three local ClickHouse servers with data in `data/granite-cluster`
and HTTP ports 18133–18135. Native ports follow the HTTP ports for all configured
servers, starting at 18136 for a three-stage cluster. One `clickhouse keeper` follows
those, on the port after the native range, with its data in `data/granite-cluster/keeper`:
the stages share their KV cache through it. Rerun the same setup command to reuse loaded data
and start any stopped servers. If loading was interrupted, setup retries the
unfinished nodes and keeps the completed ones. The demo starts any stopped servers
in an already configured cluster before generating text. If a node fails to start,
setup prints its startup output, which is also saved as `startup.log` in that node’s
data directory.

Use `scripts/setup_cluster.sh stop` to stop the servers and `scripts/setup_cluster.sh start`
to restart them using the existing data, without the GGUF file.
For a throughput comparison, pass `--baseline` to the initial setup. If you already
have a cluster, use a separate directory and port range for the comparison:

```bash
export CLUSTER_DIR="$PWD/data/granite-benchmark"
export BASE_HTTP_PORT=18233
scripts/setup_cluster.sh models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --baseline
scripts/demo_granite.sh "What is the capital of Japan?" 8
```

The demo submits one ClickHouse query per generation. Each iteration of its SQL
generation loop sends one HTTP request to the next ClickHouse stage. That server runs
all of its local layers, and the last stage also picks the next token. The
query uses direct HTTP dictionaries for these requests.

No node holds the state of a generation. The KV cache lives in `llm_kv_cache`, a
`KeeperMap` table every stage reads and writes, addressed by
`llm_kv_key(model, session, layer, position)`: one znode per layer and position.
The initiating server draws a session id in the anchor of its recursion and passes
only that and the activations, so a stage request does not grow with the context.
A stage reads the rows of its own layers for every position before the first one it
was sent, and writes the new ones before answering. The last step of the generation
drops that session's rows.

A `SELECT` cannot write — there is no `INSERT` usable as an expression — so the
stage's reply and its cache write are separate HTTP handlers. `/llm/stage` returns
the activations; `/llm/kv-put` has an `INSERT` as its only statement and answers with
an empty body, which `dictGet` reads as `''`. Concatenating that empty string into the
reply makes the write a data dependency of the reply, which is what orders them.
`/llm/kv-drop` does the same for the `DELETE`. A `predefined_query_handler` runs its
first `<query>` and nothing else, so one route cannot both write and return a value.

The demo timing includes tokenization, prefill and decode. Chat formatting, text
decoding and model loading are outside the timed region. With a baseline, both
queries use the same formatted prompt and output limit. The script checks the
output token IDs for equality. Use `RUNS=3 scripts/demo_granite.sh` to compare
median throughput across repeated runs.

For manual deployments, the alternative `llm_generate_distributed` path uses
per-projection distributed joins and requires the
[recursive GLOBAL JOIN fix](https://github.com/ClickHouse/ClickHouse/pull/139645).
Use `load-stage` to split a GGUF across ClickHouse servers. Each server loads a contiguous,
zero-based, half-open range of Transformer layers. The first server holds the tokenizer and
input embeddings. The last holds the output norm and projection, including the copy of the
embedding matrix needed for a tied head.

For example, split Qwen3 0.6B's 28 layers across two data directories. Use the same GGUF and
model name on both nodes. Load the directories while their servers are stopped.

```bash
for stage in 0 1; do
    clickhouse local --path "data/stage-${stage}" --queries-file sql/schema.sql
done

uv run clickhouse-llm load-stage models/Qwen3-0.6B-Q8_0.gguf \
    --db data/stage-0 --model qwen3-0.6b --start 0 --end 14
uv run clickhouse-llm load-stage models/Qwen3-0.6B-Q8_0.gguf \
    --db data/stage-1 --model qwen3-0.6b --start 14 --end 28
```

To run both servers on localhost, start one per terminal from the repository root. Set
`stage=0` in the first terminal and `stage=1` in the second.

```bash
stage=0
db="data/stage-${stage}"
clickhouse server --config-file=config/config.xml -- \
    --path="${db}/" --tmp_path="${db}/tmp/" --user_files_path="${db}/user_files/" \
    --format_schema_path="${db}/format_schemas/" --logger.log="${db}/server.log" \
    --logger.errorlog="${db}/server.err.log" \
    --http_port="$((18123 + stage))" --tcp_port="$((19000 + stage))"
```

Install the distributed function on the first server, where the token embeddings
and tokenizer are stored. Pass the native endpoints of the servers holding the
checkpoint. Each server can use its existing ClickHouse network access settings.

```bash
clickhouse client --port 19000 --queries-file sql/distributed.sql
```

```sql
SELECT llm_detokenize(
    'qwen3-0.6b',
    llm_generate_distributed(
        'qwen3-0.6b', '127.0.0.1:19000,127.0.0.1:19001',
        llm_chat('qwen3-0.6b', 'What is the capital of Japan?'), 32
    )
);
```

ClickHouse drives prefill and greedy decode with one recursive CTE. The working
table on the first server holds hidden states and the KV cache for the life of the
query. Distributed joins send activations to nodes with the matching weight rows
to perform attention and FFN projections and the output head. The initiating
server combines those results and computes causal attention over the KV rows.

## Models

The functions are the same for every model.
They read the model's hyperparameters, stop tokens, tokenizer regexes and chat template strings from its row of the `models` table, and its weights, vocabulary and merges from its partition of the other tables.

The loader takes GGUF files whose architecture (`general.architecture`, llama.cpp's name for the kind of network) is `granitemoe`, `qwen3` (dense Qwen3, such as Qwen3 0.6B) or `qwen3moe` (Qwen3 mixture of experts, such as Qwen3 30B-A3B).

The weights and metadata are partitioned by model. Reloading a model replaces its partitions. Removing it drops them.

```bash
uv run clickhouse-llm drop --db data/llm --model qwen3-0.6b
```

The three models in one database on the same Linux machine with 30 GB of RAM, each answering "What is the capital of Japan?":

| Model | Answer | Time |
|---|---|---:|
| Qwen3 30B-A3B | The capital of Japan is \*\*Tokyo\*\*. | 387 s |
| Qwen3 0.6B | The capital of Japan is \*\*Osaka City\*\*. | 67 s |
| Granite 3.1 1B-A400M | The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok | 147 s |

Qwen3 0.6B's wrong answer is its own: llama.cpp gives the same tokens.
