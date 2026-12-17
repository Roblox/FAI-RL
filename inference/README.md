# FAI-RL Inference

High-performance inference system for generating text completions from language models. Supports three inference modes: local fine-tuned models, vanilla HuggingFace models, and API-based inference. Features include automatic PEFT/LoRA checkpoint handling, template-based prompts with variable substitution, and flexible configuration.

## 🚀 Quick Start

### Basic Inference

```bash
# Run inference on a local fine-tuned model (including PEFT/LoRA checkpoints)
fai-rl-inference --recipe recipes/inference/llama3_3B.yaml

# Run inference on multiple checkpoints (batch inference)
fai-rl-inference --recipe recipes/inference/llama3_3B_multi_ckpt.yaml

# Run inference on a vanilla HuggingFace model
fai-rl-inference --recipe recipes/inference/llama3_vanilla_3B.yaml

# Run inference using an API endpoint (OpenAI, hosted LLM, etc.)
fai-rl-inference --recipe recipes/inference/llama3_3B_api.yaml

# Run inference with a local file as the dataset (.jsonl / .json / .csv / .parquet)
fai-rl-inference --recipe recipes/inference/llama3_3B_local_csv.yaml

# Run inference with debug mode for detailed logging
fai-rl-inference --recipe recipes/inference/llama3_3B.yaml --debug

# Run inference in background with nohup
fai-rl-inference --recipe recipes/inference/llama3_3B.yaml --nohup

# Run multimodal (image + text) inference on a fine-tuned VLM checkpoint
CUDA_VISIBLE_DEVICES=0 fai-rl-inference --recipe recipes/inference/qwen2_5_vl_3b.yaml

# Run data-parallel inference with one model replica per GPU
fai-rl-inference --recipe recipes/inference/qwen3_vl_30b_a3b.yaml --num-gpus 8
```

### Multi-GPU Inference

Use `--num-gpus N` when the model fits on one GPU and you want higher dataset
throughput. The launcher starts `N` torchrun workers, pins one complete model
replica to each GPU, and dynamically claims dataset rows from a shared atomic
work queue so faster workers never sit idle while slower workers finish
variable-latency generations. Temporary rank outputs are merged by rank 0 into
the configured `output_file` in exact original row order. The job must allocate
and expose at least `N` CUDA devices.

Workers claim 1 row at a time by default. Set `FAI_RL_INFERENCE_CHUNK_SIZE` to a
positive integer to claim larger batches if desired.

Ranks publish their temporary outputs atomically and may finish at different
times; rank 0 waits for every completion marker before merging. Process-group
setup and this result rendezvous both default to a one-hour timeout. Set
`FAI_RL_DISTRIBUTED_TIMEOUT_SECONDS` to a positive number of seconds to override
that limit for unusually long or variable-latency workloads.

This is data parallelism, not tensor parallelism: each GPU must have enough
memory for the complete model. Without `--num-gpus`, inference remains a
single-process run and `device_map="auto"` may shard a model across visible GPUs
only when needed for model capacity.

### vLLM Inference

Set `use_vllm: true` to generate with [vLLM](https://docs.vllm.ai) instead of
transformers' `generate()`. It needs CUDA and the `vllm` extra
(`pip install -e ".[vllm]"`); on CPU or MPS inference falls back to transformers
with a warning. See `recipes/inference/qwen3_4b_vllm.yaml`.

```yaml
inference:
  use_vllm: true
  vllm_gpu_memory_utilization: 0.9  # Share of each GPU for weights and KV cache
  vllm_tensor_parallel_size: 1      # GPUs per engine; must divide --num-gpus
  vllm_max_model_length: 8192       # Longest prompt + answer; null = model maximum
```

Each worker started by `--num-gpus` runs one vLLM engine on its GPU, colocated
the way GRPO's vLLM rollouts are. Instead of claiming rows one at a time, every
engine takes a fixed share of the dataset and generates it in batches of 1024
rows, which vLLM schedules in parallel. With `vllm_tensor_parallel_size: N`,
each group of N workers shares one engine and one share, for models that do not
fit on one GPU. Results are merged in the original row order, as before.

The output is the same as with transformers: chat, flat, and tool-calling
prompts are tokenized identically, VLM rows pass their images and sampled video
frames to vLLM, `json_schema` and thinking use the same xgrammar constraint, and
the confidence column is the geometric mean probability of the generated tokens.
Sampling uses the recipe's `temperature`, `top_p`, and `max_new_tokens` with the
model's `generation_config.json` defaults (`repetition_penalty`, `top_k`,
`min_p`), as `generate()` does.

S3 checkpoints are downloaded once per node. vLLM cannot load a PEFT/LoRA
adapter as a model, so one worker per node merges the adapter into its base model
and saves the merged weights to a temporary directory first. If one row is
invalid, for example a prompt longer than `vllm_max_model_length`, vLLM rejects
its batch; the batch is then retried row by row so only that row fails.

### Multimodal (VLM) Inference

To run inference on a vision-language model fine-tuned with the `sft_vlm` algorithm, set **`image_columns`** in the recipe. Its presence switches inference into VLM mode: for each row, the image URL/path in those columns is fetched into a PIL image and fed to the model alongside the templated text prompt. See `recipes/inference/qwen2_5_vl_3b.yaml`.

Key VLM recipe fields (under `inference:`):
- `image_columns` — list of dataset columns, each holding an image URL / `s3://` URI / local path (or a list of them). Every image found across these columns (in order) is fed to the model, so a row can carry **multiple images**. **Required to enable VLM mode.** Mirrors the `sft_vlm` trainer's `image_columns`.
- `image_cache_dir`, `image_fetch_timeout`, `image_fetch_retries`, `max_image_pixels` — image-fetch settings (mirror the training recipe).
- `system_prompt` — prompt template (filled per row from `dataset_columns`); becomes the user text shown with the image(s).

For multiple images per row, list more than one column (e.g. `image_columns: ["image_a", "image_b"]`) — the processor receives one image placeholder per fetched image, in column order. See `recipes/inference/qwen2_5_vl_3b_multi_image.yaml`.

VLM mode loads the model as `AutoModelForImageTextToText` + `AutoProcessor`, automatically detects and merges PEFT/LoRA adapters, and supports the same multi-checkpoint, CSV-output, and S3-upload workflow as text models. It is **local-model only** — API endpoints are not supported for VLMs.

Models whose processor or tokenizer ships as repo code (an `auto_map` in its config files), such as Qwen4, need `trust_remote_code: true` under `inference:`, the inference counterpart of `model.trust_remote_code` in training. It applies to every processor, tokenizer, and model load, and to the vLLM engine.

### Chat (Split) Mode

By default, `system_prompt` is a single **flat** template that becomes the entire prompt fed to the model. Setting **`user_prompt`** switches inference into **chat mode**, structuring each row as proper conversation turns instead:

- `system_prompt` (optional) → a **system-role** turn.
- `user_prompt` (required for chat mode) → a **user-role** turn.
- The model generates the **assistant** turn — so, unlike the `sft` trainer's split mode, there is **no `assistant_prompt`**.

Both are `str.format()` templates keyed by `dataset_columns` (e.g. `user_prompt: "{prompt}"`), exactly like the flat `system_prompt`. In chat mode the model's chat template is applied with `add_generation_prompt=True`, so system/user roles are honored (rather than concatenated as raw text). This works across all three paths: local text, VLM (system turn prepended before the image+text user turn), and API (OpenAI/default → `system` message; Anthropic → top-level `system` field; Gemini → `system_instruction`).

Leave `user_prompt` unset to keep the legacy flat `system_prompt` behavior — existing recipes are unaffected. See `recipes/inference/llama3_3B_chat.yaml`.

### Tool-Calling Inference

Models trained on tool-calling conversations with the `sft` trainer (`data.messages_column`) run on the same OpenAI-format rows. Set **`messages_column`** (and optionally **`tools_column`**) instead of `user_prompt`:

```yaml
inference:
  dataset_name: "data/sft/example_tool_calling_inference_data.jsonl"
  dataset_columns: ["messages", "tools"]
  messages_column: "messages"   # system/user/assistant/tool messages, assistant tool_calls
  tools_column: "tools"         # per-row OpenAI function definitions (optional)
```

For each row, the conversation is rendered with its tools through the model's chat template (`add_generation_prompt=True`), and the model generates the next assistant turn. Trailing assistant messages are dropped first, so a held-out SFT row predicts its final assistant turn; to evaluate a mid-conversation tool call, end the row at the user or tool message before it. `system_prompt`, if set, is prepended verbatim to conversations without a system message, as in training. Rows that are not valid conversations are skipped with an error message.

The raw generated text goes to `response_column`. The tool calls parsed from it go to `tool_calls_column` (default `__tool_calls`) as a JSON list in the training format, `[{"type": "function", "function": {"name": ..., "arguments": {...}}}]`, or `[]` when the model replied in text. The messages and tools columns, when listed in `dataset_columns`, are written as JSON too. A tokenizer with a `response_schema` parses its own output; otherwise the parser reads `<tool_call>` blocks holding JSON (Qwen3, Hermes) or `<function=...>` XML (Qwen3.5 and later), and responses that are entirely a JSON call or list of calls (Llama 3.x, Mistral). Calls that do not parse are left out, and calls to undeclared tools are kept so they can be scored.

Tool-calling inference is for local text models: it cannot be combined with `user_prompt`, `image_columns`/`video_columns`, `json_schema`/`json_schema_from_column`, or API endpoints. See `recipes/inference/llama3_3B_tool_calling.yaml`.

### Dataset sources

Inference uses the same dataset loader as training. Set `inference.dataset_name` to a HuggingFace Hub id, a local file path, or an `s3://` URI — the file extension selects the loader.

**Supported file formats**

| Extension | Format |
|-----------|--------|
| `.jsonl` | Newline-delimited JSON (recommended) |
| `.json` | JSON array |
| `.csv` | Comma-separated values |
| `.parquet` | Apache Parquet |

Relative paths are resolved from the directory where `fai-rl-inference` is launched. A missing local file raises `FileNotFoundError` (it is not treated as a Hub id). Hub datasets still use `dataset_name` plus `dataset_split` (and optional `dataset_subset`).

```yaml
inference:
  dataset_name: "data/eval.jsonl"   # or s3://bucket/eval.jsonl, or org/hub-dataset
  dataset_split: "test"             # used for Hub ids; ignored for local/S3 files
  dataset_columns: ["question", "response"]
  response_column: "__response"   # the dataset already has a "response" column
```

> **Running with Local Code**: If running directly from the repository, use `python inference/inference.py` instead of `fai-rl-inference`:
> ```bash
> python inference/inference.py --recipe recipes/inference/llama3_3B.yaml
> ```

### Runtime Parameter Overrides

Override configuration parameters directly from command line:

```bash
# Override model paths and output file
fai-rl-inference --recipe recipes/inference/llama3_3B.yaml \
  'inference.model_paths=["models/my_custom_model/checkpoint-100"]' \
  inference.output_file=outputs/your-output.csv

# Override generation parameters
fai-rl-inference --recipe recipes/inference/llama3_3B.yaml \
  inference.temperature=0.7 \
  inference.max_new_tokens=512 \
  inference.do_sample=false
```

Hybrid reasoning models can explicitly enable or disable thinking while
rendering local text or VLM chat prompts:

```yaml
inference:
  user_prompt: "{question}"
  enable_thinking: false
```

Omit `enable_thinking` to preserve the model chat template's default. Templates
that do not implement this option ignore it.

### Structured (JSON) Output

Set `json_schema` (a mapping or a JSON string) to constrain local text and VLM
generation to JSON that matches the schema. Requires `pip install "FAI-RL[structured]"`.

```yaml
inference:
  json_schema: {type: object, properties: {decision: {enum: [allow, block]}}, required: [decision]}
```

Each row gets `__parse_ok` and `__schema_error` columns; rows whose generation fails
are kept and flagged, and only `__parse_ok` rows count as successful in the summary.
Thinking follows `enable_thinking` as it does without a schema; when it is unset,
the chat template's default applies (Qwen3 thinks by default), and flat prompts
without `user_prompt` never think. A thinking model thinks first, the text before
`</think>` goes to a `__reasoning` column, and only the JSON after it is validated.
`enable_thinking: true` needs a `<think>…</think>` model such as Qwen3 and chat
mode; others fail at startup. Thinking has no separate budget, so output that runs out of
`max_new_tokens` (while thinking or in the JSON) is flagged `__parse_ok=False`. API
inference is not supported.
With a schema, the confidence column also averages over schema-constrained tokens, so it reads
higher than in an unconstrained run: use it to rank rows, not as a calibrated probability.
See `recipes/inference/qwen3_4b_json_schema.yaml`.

Instead of `json_schema`, set `json_schema_from_column: <column>` to infer the schema at
startup from JSON objects in that dataset column (for example, reference outputs). The
whole column is read (```json fences are stripped) and at least half of its non-empty cells
must be JSON objects. Keys found in every row are `required`, values seen as both integers and
decimals become `number`, mixed types become `anyOf`, and strings with at most 20 distinct
values that repeat on average become an `enum`. The inferred schema is printed and saved
in the summary JSON, so you can copy it into `json_schema` and adjust it. Each inferred enum is
also logged as a warning, because generation can then only produce those values; set
`json_schema_infer_enums: false` to keep inferred strings as plain strings.

### Hosted API Inference

Setting `model` plus `api_key` (or `api_key_env`) sends each row to `api_endpoint`
instead of loading a model. The provider is detected from the endpoint hostname
(OpenAI, Gemini, Anthropic); any other host gets an OpenAI-compatible chat-completions
request (`utils/hosted_llm_config.py`). See `recipes/inference/llama3_3B_api.yaml` and,
for a gateway that takes the key in a custom header, `recipes/inference/openai_compatible_distill.yaml`:

```bash
export GATEWAY_API_KEY=...   # read at run time, never written anywhere
fai-rl-inference --recipe recipes/inference/openai_compatible_distill.yaml \
  inference.dataset_name=data/prompts.jsonl
```

API fields (under `inference:`, all optional):

| field | default | meaning |
|---|---|---|
| `api_key_env` | `null` | Read the key from this environment variable instead of `api_key` (set one, not both). A missing or empty variable fails at startup. |
| `api_auth_header` / `api_auth_prefix` | `Authorization` / `"Bearer "` | Header carrying the key and the text before it. Non-default values apply to every provider; for example `X-Api-Key` and `""`. |
| `api_extra_headers` | `{}` | Extra request headers. |
| `api_extra_body` | `{}` | Merged into the request JSON (e.g. `{reasoning_effort: high}`). |
| `api_timeout_seconds` | `120` | Per-request timeout. |
| `api_max_retries` | `6` | Retries on 429, 408, 5xx, timeouts and connection errors, with exponential backoff and jitter. `Retry-After` is honored. Other 4xx errors are not retried. |
| `api_retry_backoff_seconds` | `2.0` | Base backoff (doubles per attempt, capped at 60s). |
| `api_concurrency` | `1` | Concurrent in-flight requests. |
| `api_requests_per_minute` | `null` | Client-side request rate cap. |
| `api_max_tokens_field` | `max_tokens` | Request field for `max_new_tokens` (`max_tokens` or `max_completion_tokens`). |
| `temperature` / `top_p` | `1.0` / `0.9` | `null` omits the field from the request. |
| `messages_output_column` | `null` | Write the system/user/assistant conversation as a JSON list per ok row (`null` on error, truncated and filtered rows), ready for SFT `data.messages_column`. |
| `shard_rows` | `0` | `>0` writes every N finished rows to `shards/part-NNNNN.jsonl` next to `output_file` (and to `s3://{s3_bucket}/{s3_prefix}/shards/` with `s3_upload_results`). A rerun reads existing shards (local, then missing ones from S3), skips their `ok` / `truncated` / `filtered` row ids and sends `error` rows again. `shards/run.json` records the model, endpoint, prompts, generation settings and dataset; a rerun with different values, or whose dataset rows no longer match the shards, stops with an error (use a new `output_file` or delete `shards/`). |
| `max_rows` | `null` | Only the first N rows of the selected split are processed (local and API inference). `progress.json` `total` is `min(N, rows)`; shard rows beyond the cap are ignored on resume. |
| `progress_file` | `null` | Progress JSON written (and uploaded) after every shard: `total, done, ok, truncated, filtered, error, prompt_tokens, completion_tokens, updated_at, state` (`running` / `completed`). A bare file name goes next to `output_file`. |

Each API row also gets these columns (names configurable): `__row_id` (0-based input
row, `row_id_column`), `__status` (`ok` / `truncated` / `filtered` / `error`, `status_column`), `__error`
(`error_column`), `__finish_reason` (`finish_reason_column`), `__prompt_tokens` and
`__completion_tokens` (prefix `usage_columns`), and `__reasoning` (`reasoning_content`
when returned, `reasoning_column`). Failed rows are kept with `__status: error`; the run
still exits 0 and the summary's `failed_examples` counts them. A row whose answer stopped
at `max_new_tokens` (finish reason `length`, `max_tokens` or `MAX_TOKENS`) gets
`__status: truncated`: it keeps the partial `__response`, its `messages_output_column` is
`null` so SFT skips it, and `truncated_examples` and progress `truncated` count it. Thinking
models (Gemini 3.x) spend part of `max_new_tokens` on hidden reasoning, so give them 2048 or
more. A row the provider's content filter stopped (finish reason `content_filter`,
`refusal`, `SAFETY`, `RECITATION`, ...) gets `__status: filtered`, no
`messages_output_column` conversation, and is counted in `filtered_examples`. It exits
non-zero on setup errors and when every request of the first shard (or the first 100
requests without shards) fails, for example on a bad key or model id; on a resume whose
shards already hold answers, only when they all fail with HTTP 401/403. The API key and header values are redacted (`***`) in
the summary `config`, logs, error columns and logged overrides.

API mode is single-process (use `api_concurrency`, not `--num-gpus`) and cannot be
combined with `model_paths`, `messages_column`, `json_schema` or image/video columns.

## 📊 Output

### Output Files

Inference writes `output_file` as JSONL when it ends in `.jsonl` (one JSON object per
row) and as CSV otherwise, plus `<output stem>_summary.json`:

```
outputs/
└── llama3_3B_Inst_SFT_lora_v1_checkpoint100_inference.csv
```

### Output Format

Every generated column name can be set in the recipe:

```yaml
inference:
  response_column: "response"            # Model response (default: "response")
  confidence_column: "confidence"        # Response confidence (default: "confidence")
  parse_ok_column: "__parse_ok"          # json_schema only (default: "__parse_ok")
  schema_error_column: "__schema_error"  # json_schema only (default: "__schema_error")
  reasoning_column: "__reasoning"        # json_schema with thinking (default: "__reasoning")
  tool_calls_column: "__tool_calls"      # messages_column only (default: "__tool_calls")
```

If a column in `dataset_columns` has the same name as a generated column, inference fails at startup instead of overwriting it.

The CSV file contains the following columns:
- **Input columns**: All columns specified in `dataset_columns` (e.g., `persona`, `prompt`)
- **Checkpoint column** (multi-checkpoint only): Identifies which checkpoint generated each response (column name specified by `checkpoint_column`, default is `checkpoint`)
- **Response column**: The model's generated response (column name specified by `response_column`, default is `response`)
- **Confidence column**: Geometric mean of the generated-token probabilities, from 0 to 1 (column name specified by `confidence_column`, default is `confidence`). API inference leaves this value blank when the endpoint does not return token probabilities.
- **Structured-output columns** (only with `json_schema`): `__parse_ok`, `__schema_error` and `__reasoning` by default (set by `parse_ok_column`, `schema_error_column`, `reasoning_column`); see [Structured (JSON) Output](#structured-json-output)
- **Tool-calls column** (only with `messages_column`): parsed tool calls as a JSON list (set by `tool_calls_column`, default `__tool_calls`); see [Tool-Calling Inference](#tool-calling-inference)
- **Metadata**: Generation parameters used (temperature, top_p, max_new_tokens)

### Multi-Checkpoint Inference

When running inference on multiple checkpoints, all results are combined into a single CSV file with an additional `checkpoint` column:

```csv
persona,prompt,checkpoint,response,confidence
"helpful assistant","What is AI?","models/checkpoint-100","AI is artificial intelligence...",0.87
"helpful assistant","What is AI?","models/checkpoint-200","AI stands for artificial...",0.81
"helpful assistant","What is AI?","models/checkpoint-300","Artificial Intelligence is...",0.79
```

## 🐛 Troubleshooting

### Slow Inference
- Set `use_vllm: true` to batch generation with vLLM (see [vLLM Inference](#vllm-inference))
- Reduce `max_new_tokens` if not needed
- Ensure model is loaded on GPU (not CPU)
- Consider using smaller models for faster generation

### Out of Memory
- Reduce batch size (processed internally)
- Use a smaller model
- Reduce `max_new_tokens`

### Poor Quality Outputs
- Adjust `temperature` (try lower values for more focused outputs)
- Refine `system_prompt` to provide better context
- Ensure model is properly trained for the task
- Try different `top_p` values

### Missing Outputs
- Check `output_file` path is writable
- Verify `dataset_columns` match your dataset
- Enable `--debug` flag for detailed error messages