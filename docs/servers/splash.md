# Splash

## How it is detected
`GET /status` returns JSON with `schema_version`, `identity` and `instance`; `/v1/models` says `owned_by: splash`.
Splash exposes no version number, so the label carries the first 8 hex digits of `identity.cache.build_id`
(`src-<sha256>`); the full id is kept in the state header. `--server-version` overrides the label.

## Telemetry read
- `timings` (llama.cpp style, with `cache_n`) and `metrics`: `request_latency`, `decode`, `prefill`, `cache` (feeding
  `Cache efficiency` and cache-miss detection).
- `metrics.speculation`: drafted, accepted and cycles when speculative decoding runs.
- `prompt_progress` chunks while the prompt is prefilled.

## Prefill progress
Yes, with `"return_progress": true` (same mechanism as llama.cpp, including the resend without it on HTTP 400).

## Exact prompt token counts
Two routes count a prompt without running inference. Recorded 2026-12-05 against Splash 1.7.6-m1 serving
unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL (ctx 1024k), depth case `DP_008K_P10`, thinking off; the three numbers
(`/count_tokens`, the `/apply-template` + `/tokenize` pair and the request's own `prompt_tokens`) agree:

- `POST /v1/chat/completions/count_tokens` with the request payload minus `stream`/`stream_options` answers
  `{"input_tokens": 6294}` (Splash's `docs/api.md`: it counts the chat template too and works beyond the serving
  context).
- `POST /apply-template` with `{messages, chat_template_kwargs}` answers `{"prompt": ...}` (about 23 KB for the
  8k case), and `POST /tokenize` with `{"content": <prompt>, "add_special": false}` answers `{"tokens": [...]}`:
  6294 tokens.
- The bench also sends the payload's `model` in both bodies (llama.cpp's router mode needs it). Recorded on Splash
  1.7.7 (unsloth/Qwen4-35B-A3B-MLX-4bit), same case and thinking off: Splash accepts it and returns the same 6294
  token ids (`tests/data/splash_*_with_model.*`).
- The same server reported `prompt_tokens` 6294 for `DP_008K_P10` in a real depth run: the count equals what the
  request costs.

`bench/backend.count_prompt_tokens` tries `count_tokens`, then `input_tokens`, then `tokenize`, and a depth run prints
`prompt tokens of <model>: counted by the server (/chat/completions/count_tokens)` above the model's table. A route
Splash does not have (e.g. `/v1/chat/completions/input_tokens`) answers 404 with
`{"error":{"message":"not found","type":"invalid_request_error","code":"not_found"}}`, which marks the route absent.
The recorded bodies are in `tests/data/splash_*`.

## Cache isolation (`cache_salt`)

Splash isolates a request's cache with a `cache_salt` string: a salt no other request used computes what it would
have computed on a server that served nothing before (Splash's `docs/api.md`), and a request shares only the cache
of its own salt. The bench gives every run a salt of its own (`arb-` plus 16 hex digits), so a run starts as cold
as a fresh server while its requests still share cache. Recorded live 2026-12-05 on Splash 1.7.6-m1 (M2 Max),
depth case `DP_008K_P50`, prompt 6277 tokens:

| Request | cached_tokens |
|---|---|
| no salt | 0 |
| salt 1 | 0 (does not share the unsalted cache) |
| salt 1 again | 6,272 |
| no salt | 6,272 (shares the first no-salt request) |
| new salt 2 | 0 |

Splash 1.7.7 (M4 Air, `DP_008K_P10`, prompt 6294) isolates the same way, with identical answers and `prompt_tokens`
in every request:

| Request | cached_tokens |
|---|---|
| no salt | 0 |
| no salt again | 6,272 (shares the first no-salt request) |
| salt 1 | 0 |
| salt 1 again | 6,272 |
| new salt 2 | 0 |

`cache_salt: ""` is refused with HTTP 400 `cache_salt must be a non-empty string`. 1.7.7 also keys its tokenizer
cache by salt (`server/tokenization.py`: `encode(text, salt)`), so the bench's count requests carry the pass's
salt with a `-count` suffix, keeping the real request's tokenization cold.

The salt is per run, per `--repeat` pass (`<salt>-r<pass>`) and per `--parallel` clone stream (`<salt>-clone-1`,
…); `--resume` reuses the salt the state header recorded, and `--cache-salt off` sends none. A state with no
recorded salt (one written before the field, or with `--cache-salt off`) resumes with none. A salted run marks no
repeat pass a warm start (each pass is cold on its own salt), and a clone's prompt is unchanged: the salt, not a
marker line, does the isolating. The recorded streams are in `tests/data/splash_cache_salt_*`.

## Useful server flags
Splash's own options (context size, prompt cache, speculative decoding) are documented with the server: check your
version. For a fair comparison note the Splash build id in the run, because results move between builds.

## Images (vision suite)
Seen once, in a real run: Splash 1.7.3 (`1.7.3-m1.1-20-gc885f595`) serving a model without vision answered an image
request with the error message `image input is not supported: this model is serving without vision`. The vision suite
matched it, reported `vision not supported by server/model: ...` and ended with 1 FAIL and 4 SKIP. This is the message
as the benchmark reported it on the console, not a raw HTTP capture; the HTTP status was not recorded.

## Sample report (quickstart, Qwen3.8-27B)

Quickstart reports for Qwen3.8-27B on this server: [GGUF](captures/splash-gguf.md), [MLX](captures/splash-mlx.md).
