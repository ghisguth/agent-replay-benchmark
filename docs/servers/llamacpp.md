# llama.cpp (llama-server)

## How it is detected
`GET /props` returns JSON with `build_info` (e.g. `b6123-1a2b3c4`), `total_slots` or `default_generation_settings`.
The version shown is the build number, the model file name comes from `model_path`.

## Telemetry read
- `timings` in the last SSE chunk: `prompt_ms`, `prompt_n`, `predicted_n`, `prompt_per_second`,
  `predicted_per_second`, and `cache_n` (cached prompt tokens) where the build sends it. With speculative decoding
  `draft_n` and `draft_n_accepted` feed `Draft acceptance`.
- `prompt_progress` chunks while the prompt is prefilled.
- OpenAI `usage` for the token counts (with `cache_n` or `cached_tokens` feeding `Cache efficiency` and cache-miss
  detection).

## Prefill progress
Yes. The benchmark adds `"return_progress": true` to streaming requests. A server that answers HTTP 400 gets the request
again without it, and progress is off for the rest of the run. `--no-prompt-progress` turns it off.

## Cache isolation (`cache_salt`, `cache_prompt`)

llama.cpp accepts `cache_salt` but ignores it: the recorded captures (2026-12-05, b12881-779b413a6, depth case
`DP_008K_P90`) answered salts `rb-salt-1`, `rb-salt-2` and `""` all from cache (5985 of 5986 tokens cached), without
an error. The bench sends the field to Splash only (`transport.SALT_BACKENDS`): sending it here would suggest an
isolation that does not happen, and `--cache-salt` has no effect on this server. The recorded streams are in
`tests/data/llamacpp_cache_salt_*`.

llama.cpp honours `cache_prompt: false`: a request carrying it false computes its whole prompt (recorded: cached 0,
`prompt_n` 5986 — `tests/data/llamacpp_cache_prompt_false*.sse`), but it isolates nothing: the next plain request is
a full hit again (`llamacpp_cache_prompt_after.sse`). The bench sends it only to the depth suite's cold cases
(`DP_`, `transport.COLD_PROMPT_BACKENDS`), forcing them to compute the whole prompt; it is never sent for replays,
other suites, the warm probes (`DW_`) or the count requests.

## Token counts
Exact prompt counts: `POST /v1/chat/completions/input_tokens` with the request payload minus
`stream`/`stream_options` answers `{"input_tokens": 5986, "object": "response.input_tokens"}` — recorded
2026-12-05 against llama.cpp b12881-779b413a6 in router mode serving unsloth/gemma-4-E4B-it-qat (depth case
`DP_008K_P90`), and equal to the `prompt_tokens` the same server reported for the live depth request. It is the
second route `bench/backend.count_prompt_tokens` tries (after Splash's `/count_tokens`, which llama.cpp answers
404). The root `/apply-template` + `/tokenize` pair also counts here, but in router mode both bodies need the
payload's `model` (400 `model name is missing from the request` without it), and with `add_special: false` the
count is one token short of the exact route (5985 vs 5986: the BOS token), so the exact route comes first. The
recorded bodies are in `tests/data/llamacpp_*`.

## Useful server flags
- `-m FILE.gguf`: the model. `-ngl 99`: offload all layers to the GPU.
- `-c N` (`--ctx-size`): the context for all slots together. With `-np N` slots each gets `N / np`, so use `-np 1`
  for a long replay (the quickstart needs 24k, `large` 128k, `full` 236k).
- `--jinja`: use the model's chat template; needed for tool calls.
- `-fa on`: flash attention (older builds take plain `-fa`: check your version).
- `--cache-reuse N` and the default prompt cache: a replay appends to the previous prompt, so reuse decides the
  prefill cost. Check your version for the exact defaults.
- `--thinking on|off` sends `chat_template_kwargs.enable_thinking` (replay requests record it as true).
- `--reasoning-format`, `--reasoning-budget`: how thinking is returned and capped (check your version).

```bash
llama-server -m Qwen3.8-27B-Q8_0.gguf -c 262144 -np 1 -ngl 99 --jinja --port 8080
python3 replay_bench.py --preset quickstart --endpoint http://localhost:8080/v1
```

## Images (vision suite)
`--suite vision` needs a vision model and its projector: `llama-server -m MODEL.gguf --mmproj MMPROJ.gguf ...`.
Without `--mmproj` the server is expected to answer a request with an image part with HTTP 500 and the message
`image input is not supported - hint: if this is unexpected, you may need to provide the mmproj`; the benchmark then
reports `vision not supported by server/model: ...` once and sends no more vision cases. That message text was
observed from llama.cpp b12881; the HTTP status (500 per the source) is still unconfirmed.
`tools/mock_server.py --no-vision` answers the same way. Splash words the same refusal differently, see
[Splash](splash.md#images-vision-suite); the suite matches both.

## Sample report (quickstart, Qwen3.8-27B)

The quickstart report for Qwen3.8-27B on this server is in [`captures/llamacpp.md`](captures/llamacpp.md).
