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
