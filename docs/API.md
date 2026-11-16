# HTTP API

[README](../README.md)

`inz serve` listens on `http://127.0.0.1:8080` by default (`--host`, `--port`). It serves:
- the web UI at `/`;
- an OpenAI-compatible API under `/v1`;
- diagnostics.

`--api-key KEY` requires `Authorization: Bearer KEY` on the generation endpoints.

## `POST /v1/chat/completions`

The request is standard OpenAI chat. Supported fields:

| Field | Notes |
|---|---|
| `messages` | `system`, `developer`, `user`, `assistant` (with `reasoning_content` / `tool_calls`), `tool` |
| `tools` | OpenAI function tools, rendered into the model's tool prompt |
| `reasoning_effort` | `high` (default; the template's `xhigh`), `medium`, `low`, or `none` to disable thinking. Also `reasoning.effort`. `inz serve --effort E` changes the default for requests that set none |
| `temperature`, `top_p`, `top_k`, `min_p` | defaults 1.0 / 0.95 / 20 / off, from the model's `generation_config.json` |
| `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed` | |
| `max_tokens` / `max_completion_tokens` | default 32768 (thinking at high effort can be long) |
| `stop` | string or array |
| `stream`, `stream_options.include_usage` | Server-Sent Events |
| `speculative` | inferenZ extension: `false` disables MTP speculative decoding for this request |

The model's output is parsed into OpenAI fields:
- the `<think>…</think>` block becomes `reasoning_content`, streamed as `delta.reasoning_content`;
- the rest becomes `content`;
- `<tool_call><function=NAME><parameter=K>V</parameter>…</function></tool_call>` blocks become `tool_calls`. Each parameter is converted to the JSON type its schema declares.

The prompt is rendered by a C port of the official `chat_template.jinja`. It is byte-identical to the Jinja reference on the test suite in `tests/chat_parity.py`. Earlier assistant turns keep their reasoning, as the template does by default.

Every response, streamed or not, ends with a `timings` object (an inferenZ extension, llama.cpp style):

```json
"timings": {"prompt_n": 1203, "prompt_cached": 1180, "prompt_per_second": 41.2,
            "predicted_n": 256, "predicted_per_second": 6.9, "ttft_ms": 830,
            "drafted": 180, "accepted": 131}
```

### Prefix reuse

The engine keeps the state of the previous request. Chat clients resend the whole history, so the new request usually extends the old one; then only the new tokens are processed.

The attention caches are positional and are simply truncated. The recurrent DeltaNet state cannot be rewound token by token. It is therefore checkpointed before the last prompt token of every request, and a request that diverges after that point restarts from the checkpoint. It is also checkpointed at the start of the last message: a client that rewrites a trailing status message every round, while the rest only grows, restarts there.

Agent harnesses send the same opening every time (instructions and tools in the system block) with a different rest, and often requests of another shape in between. So the state at the end of the system block is also saved when that block is 512 tokens or more: a later request with the same block starts after it. `--prefix-cache N` keeps the last N such openings (default 2, 0 off; up to 12288 tokens each, about 35 KB per token plus 113 MB). `timings.prompt_cached` shows how many prompt tokens were reused.

Any other divergence recomputes the prompt.

`developer` messages are system instructions: the first message is rendered as the system block, a later one as a system block where it stands (the official template accepts only a leading `system`).

### States on disk

Reading a prompt is the slow part of a request, and what is kept in RAM is lost at a restart or when another conversation takes the engine. So states are also saved as files (`--state-dir`, default `~/.cache/inferenz/state`; `off` disables):
- every opening saved by the prefix cache;
- the conversation in progress, at the start of its last message, when a request for another conversation arrives and when the server stops.

A request that cannot continue from RAM takes the longest saved state that is a prefix of its prompt. A harness that sends a growing conversation with a short changing message at the end resumes exactly where it stopped, after a restart too. A state takes 113 MB plus about 35 KB per token. `--state-space GB` (default 16) bounds the total; the least recently used files are deleted. Files belong to one model file and are checked token by token when loaded. `tests/state_disk.py` checks that the texts do not change.

### Reading ahead while idle

After a reply the engine knows most of the next prompt: the same conversation, with the reply as an assistant message. While the client runs its tools or the user reads, the engine reads that message, so the next request starts further on. It learns from the previous request whether the client resends its last message or replaces it (a status message), and it does nothing until it has seen one. A wrong guess costs the idle time and nothing else. `--no-read-ahead` turns it off; `/v1/diag` reports `read_ahead` (runs, how many were used, tokens).

## Tools

The engine parses tool calls but never runs them: executing code, reading files or calling services is the job of the harness that uses the API. A harness sends its tools in `tools`, receives `tool_calls`, runs them, and sends the results back as `tool` messages.

A call to a function or with a parameter that was not declared can only fail. When the name the model wrote is a near miss of exactly one declared name (another case or separator, or one or two wrong characters), the declared name is returned instead. Anything further away is passed through as written.

## `POST /v1/completions`

Raw text completion: `prompt` is tokenized as-is, with special tokens recognized. No chat template is applied.

## `GET /v1/models`

Returns the single model id (`qwen3.8-flash-next`).

## Diagnostics

| Endpoint | Content |
|---|---|
| `GET /v1/diag` | full JSON snapshot (see [DIAGNOSTICS.md](DIAGNOSTICS.md)) |
| `GET /metrics` | Prometheus text format |
| `POST /v1/diag/trace?tokens=N` | arm the Perfetto recorder for the next N tokens |
| `GET /v1/diag/trace` | download the last trace (`ui.perfetto.dev`) |
| `POST /tokenize` | `{"content": "..."}` → token ids |
| `GET /health` | liveness |

## Clients

Any OpenAI-compatible client works. Point it at `http://127.0.0.1:8080/v1`, with any API key unless `--api-key` is set.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Ciao!"}],"stream":true}'
```
