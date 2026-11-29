# Token-level agreement via logprobs (research)

`--reference --match calls` compares whole answers: a single flipped token early in reasoning can change everything
after it, so two quants that agree on 99.9% of tokens can look 60% alike at the call level. A per-token measure (how
often the reference's next token is also the candidate's top choice, and how far apart the next-token distributions
are) would give a low-noise quant comparison on long agent contexts.

This document is **Phase 1** (research and design). No logprob code is built yet: the project rule is to base
telemetry and detection on recorded server responses (`tests/data/`), never on guessed field names. Phases 2 and 3
start only after captures are recorded and an option below is chosen.

## 1. Server support matrix

No server in `docs/servers/` currently has a recorded logprob response in `tests/data/`. Everything below separates
what is known from repo docs or upstream server documentation from what must be verified by a capture on
`/v1/chat/completions` with tools and streaming (in particular: whether tool-call tokens and reasoning tokens carry
logprobs, or only `content` tokens).

| Server | Generated `logprobs` + `top_logprobs` on `/v1/chat/completions` (tools + stream) | Prompt / continuation scoring (teacher forcing) | Status |
|---|---|---|---|
| llama.cpp | Documented upstream on `/v1/chat/completions`; tool-call and reasoning coverage unverified | Documented upstream via native `/completion` (`n_probs`, `prompt` rendered by `/apply-template`) | Needs capture |
| Splash | Unverified | Needs a Splash scoring path (noted in `AGENTS.md`) | Needs capture |
| Kapitsa | Unverified | Unverified | Needs capture |
| Ollama | Unverified on `/v1/chat/completions` (check version) | Unverified | Needs capture |
| LM Studio | Unverified on `/api/v0/chat/completions` and `/v1/chat/completions` | Unverified | Needs capture |
| MTPLX | Unverified | Unverified | Needs capture |
| OMLX | Unverified | Unverified | Needs capture |
| mlx-dspark | Unverified | Unverified | Needs capture |
| mlx_lm.server | Unverified | Unverified | Needs capture |
| vLLM (generic) | Documented upstream (`logprobs`, `top_logprobs`); tool/reasoning coverage unverified | Documented upstream (`prompt_logprobs`, `echo`) | Needs capture |

## 2. Capture commands for the user

Run these against a local server (`PORT` and `MODEL` set for your instance) and save the raw output under
`tests/data/` using `<server>_logprobs_stream.txt` (for SSE streams) or `<server>_logprobs_nonstream.json` (for JSON).
Use small prompts with no personal data.

### A. Streaming `/v1/chat/completions` with tools and `logprobs`

Tests whether `logprobs: true` + `top_logprobs: 5` is accepted on a streaming tool-call request, what the chunk schema
looks like, and whether reasoning and tool-call deltas include `logprobs`.

```bash
curl -sS -N "http://localhost:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"${MODEL}"'",
    "stream": true,
    "temperature": 0,
    "max_tokens": 64,
    "logprobs": true,
    "top_logprobs": 5,
    "messages": [
      {"role": "user", "content": "Read README.md using the read tool."}
    ],
    "tools": [{
      "type": "function",
      "function": {
        "name": "read",
        "description": "Read a file",
        "parameters": {
          "type": "object",
          "properties": {"path": {"type": "string"}},
          "required": ["path"]
        }
      }
    }]
  }' > tests/data/<server>_logprobs_stream.txt
```

For LM Studio, also test `/api/v0/chat/completions` (the route `bench/` uses for `stats`).

### B. First-token probe (`max_tokens: 1`, `top_logprobs: 20`)

Tests the minimal request needed for Option C below (both with thinking enabled and with
`"chat_template_kwargs": {"enable_thinking": false}` where supported).

```bash
curl -sS "http://localhost:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"${MODEL}"'",
    "stream": false,
    "temperature": 0,
    "max_tokens": 1,
    "logprobs": true,
    "top_logprobs": 20,
    "messages": [
      {"role": "user", "content": "Reply with one word: hello."}
    ]
  }' > tests/data/<server>_first_token.json
```

### C. Native continuation scoring (llama.cpp and vLLM)

Only needed if evaluating Option B (true teacher forcing).

llama.cpp (`/apply-template` + `/completion` with `n_probs`):

```bash
curl -sS "http://localhost:${PORT}/apply-template" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Say hello."}]}' \
  > tests/data/llamacpp_apply_template.json

curl -sS "http://localhost:${PORT}/completion" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Hello world",
    "n_predict": 0,
    "n_probs": 5,
    "post_sampling_probs": false,
    "cache_prompt": true
  }' > tests/data/llamacpp_completion_score.json
```

vLLM (`prompt_logprobs` on `/v1/chat/completions`):

```bash
curl -sS "http://localhost:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"${MODEL}"'",
    "stream": false,
    "max_tokens": 1,
    "prompt_logprobs": 5,
    "messages": [
      {"role": "user", "content": "Say hello."},
      {"role": "assistant", "content": "Hello!"}
    ]
  }' > tests/data/vllm_prompt_logprobs.json
```

## 3. Phase 2 design options

### Option A: First-divergence margin (generated tokens)

Run both candidate and reference at `temperature: 0` with `logprobs: true` and `top_logprobs: 5`, and store the first
`M` tokens (`M = 64` covers the opening of thinking or the tool name and first argument) with their top-K logprobs.

- **Metrics:** position of the first token where candidate and reference differ; the candidate's margin for the
  reference's token at that position (e.g. second choice at `-0.1` nats vs absent from top 5); share of requests
  identical through `M` tokens.
- **Limits:** once the two runs diverge, their contexts differ, so only the prefix up to the first divergence is
  comparable. Depends on the server emitting logprobs for reasoning and tool-call tokens, not only `content`.

### Option B: True teacher forcing against the reference's answer

Render `prompt + reference answer` and ask the candidate to score every token of the reference answer.

- **Metrics:** per-token top-1 agreement and mean logprob (cross-entropy) across the *whole* answer.
- **Limits:** requires a server scoring endpoint (`prompt_logprobs` / `/completion` / Splash scoring path), exact
  chat-template rendering of tool calls and thinking (the raw tokens a model emitted for a tool call are not what
  `tool_calls` JSON stores), and storing the reference's raw completion text (thinking is only stored with
  `--save-reasoning`, and raw tool-call text is not stored at all).

### Option C: First-token distribution only

Send one probe per request (`max_tokens: 1`, `top_logprobs: 20`) to read the next-token distribution immediately after
the prompt.

- **Metrics:** top-1 agreement and KL divergence over the union of both sides' top-K (with a floor for missing mass),
  paired at every prompt position in the fixture with identical context on both sides.
- **Limits:** measures only one token per request; with thinking enabled, the first token is nearly always the
  opening think tag, so it needs `--thinking off` or a forced prefix after the think tag.

### Recommendation

Evaluate **Option C first** (smallest surface, standard OpenAI fields, cheap because output is 1 token and prefill is
cached across a replay, fits the one-send-per-case design as `--probe first-token`). Follow with **Option A** as an
extension of normal runs (`--logprobs K`) once captures confirm that streaming tool-call and reasoning tokens carry
logprobs. Pursue **Option B** only if a target server exposes continuation scoring with chat-template rendering.

## 4. Phase 3 plan (after captures and sign-off)

Once captures are in `tests/data/` and the option is agreed:

- **State:** optional compact, size-capped `logprobs` object per result; header records `K` and `M`. Never required
  by state loaders (Schema 1 compatible).
- **Reference report (`bench/reference.py`):** add rows to `stats()` and `ROWS` (`First token same %`,
  `First-token KL (median)`, `Identical through 64 tokens %`) with confidence intervals.
- **Telemetry & mock:** parse recorded response shapes from `tests/data/` and add a `tools/mock_server.py` flavour
  that emits logprobs.
- **Unsupported servers:** detect HTTP 400 and retry without logprob fields (same pattern as
  `send_with_progress_fallback` in `bench/transport.py`), reporting `logprobs not supported by this server` once.
