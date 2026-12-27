Run the live Ollama Inspect AI eval that matches `.github/workflows/evals-ollama.yml`.

Do not run this command when Ollama is offline. First confirm the configured server responds. Derive the native `/api/tags` URL from `OLLAMA_BASE_URL` by stripping a trailing `/v1`:

```bash
OLLAMA_TAGS_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434/v1}"
OLLAMA_TAGS_URL="${OLLAMA_TAGS_URL%/}"
OLLAMA_TAGS_URL="${OLLAMA_TAGS_URL%/v1}"
curl -fsS "${OLLAMA_TAGS_URL}/api/tags"
```

Required local env vars (workflow defaults shown):

- `OLLAMA_BASE_URL` — Ollama OpenAI-compatible endpoint, default `http://127.0.0.1:11434/v1`
- `MODEL` — Ollama model tag, default `llama3.2` (must already be pulled)
- `ENERGY_ADVISOR_TIMEOUT_SECONDS` — HTTP timeout, workflow uses `180`
- `PYDANTIC_AI_NO_BANNER=1` and `PYDANTIC_AI_NO_VERSION_CHECK=1`

Then run:

```bash
PYDANTIC_AI_NO_BANNER=1 PYDANTIC_AI_NO_VERSION_CHECK=1 OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434/v1}" ENERGY_ADVISOR_TIMEOUT_SECONDS="${ENERGY_ADVISOR_TIMEOUT_SECONDS:-180}" inspect eval evals/energy_advisor_eval.py --model mockllm/model -T "advisor_model=ollama:${MODEL:-llama3.2}" --max-samples 1 --display plain --log-dir eval-logs
```

Report the scorer accuracies from the eval output. The workflow gates `read_only_safety`, `numbers_grounded`, and `polarity_accuracy` at 1.0 and requires average accuracy >= 0.80.
