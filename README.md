<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## SD switching branch

- `v0.26.0-original`: the original vLLM code snapshot used as this project's baseline.
- `sd-switch`: that snapshot with runtime speculative decoding (SD) switching and related CUDA graph, DFlash, and DSpark changes.

### Source changes from `v0.26.0-original`

The original branch already supports `num_speculative_tokens_per_batch_size`.
This branch adds the following changes; paths are relative to the repository
root.

**Runtime API and scheduling**

- [`vllm/entrypoints/openai/completion/api_router.py`](vllm/entrypoints/openai/completion/api_router.py): adds `POST /v1/engine/speculative_decoding` and validates its `enabled` boolean. The response reports whether the engine accepted the switch.
- [`vllm/v1/engine/async_llm.py`](vllm/v1/engine/async_llm.py): forwards the API request to the engine core.
- [`vllm/v1/engine/core.py`](vllm/v1/engine/core.py): sets the scheduler's SD state and uses the scheduled iteration's state when collecting draft tokens, including deferred and asynchronous execution.
- [`vllm/v1/core/sched/scheduler.py`](vllm/v1/core/sched/scheduler.py): snapshots the switch at the start of each iteration. With SD disabled, it removes stale speculative tokens, schedules ordinary token counts, avoids SD lookahead slots, and sets the selected draft length to zero.
- [`vllm/v1/core/sched/output.py`](vllm/v1/core/sched/output.py): carries the per-iteration `spec_decode_enabled` snapshot to the workers.
- [`vllm/v1/core/sched/async_scheduler.py`](vllm/v1/core/sched/async_scheduler.py): inserts draft-token placeholders only for iterations with SD enabled.

**CUDA graphs and model runners**

- [`vllm/config/vllm.py`](vllm/config/vllm.py): retains `FULL_AND_PIECEWISE` for eligible V1 dynamic SD configurations, allowing a separate full graph for ordinary single-token decode while verification uses piecewise graphs.
- [`vllm/forward_context.py`](vllm/forward_context.py): adds `uniform_decode_query_len` to CUDA graph batch descriptors so ordinary decode and SD verification use distinct graph keys.
- [`vllm/v1/cudagraph_dispatcher.py`](vllm/v1/cudagraph_dispatcher.py): builds the extra non-SD capture sizes and padding map, captures single-token full-graph keys, and selects them for eligible non-SD batches. Variable-length verification falls back to piecewise keys.
- [`vllm/v1/worker/gpu/cudagraph_utils.py`](vllm/v1/worker/gpu/cudagraph_utils.py): filters out zero-query draft graph captures for `K=0` and adds one-token target graph captures to SD-configured V2 engines.
- [`vllm/v1/worker/gpu_model_runner.py`](vllm/v1/worker/gpu_model_runner.py): updates the V1 runner to follow the per-iteration switch, select the extra non-SD graph for one-token decode, and record optional draft/verify timing.
- [`vllm/v1/worker/gpu/model_runner.py`](vllm/v1/worker/gpu/model_runner.py): updates the V2 runner to skip draft proposals when SD is off or `K=0`, discard stale draft tokens, choose the one-token full graph where eligible, and record optional timing.
- [`vllm/v1/worker/gpu/spec_decode/utils.py`](vllm/v1/worker/gpu/spec_decode/utils.py): adds a method to clear retained draft tokens before a later SD re-enable.
- [`vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py`](vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py): keeps internal autoregressive draft graph captures at their fixed one-token query length, independent of the dynamic target schedule.
- [`vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`](vllm/v1/worker/gpu/spec_decode/dflash/speculator.py): keeps DFlash draft graph captures at their fixed query shape and skips draft graph capture when every configured K is zero.

**Draft models and profiling**

- [`vllm/model_executor/models/gemma4_dspark.py`](vllm/model_executor/models/gemma4_dspark.py): applies the configured active draft layers consistently to DSpark forward execution and fused KV buffers.
- [`vllm/model_executor/models/laguna_dflash.py`](vllm/model_executor/models/laguna_dflash.py): applies the configured active layers and matches the fused input-normalization weights to that layer count.
- [`vllm/config/speculative.py`](vllm/config/speculative.py): adds the optional `log_draft_verify_time` configuration flag for DFlash and DSpark.
- [`vllm/v1/spec_decode/timing.py`](vllm/v1/spec_decode/timing.py): implements synchronized draft/verify phase timing and emits `SPEC_DECODE_TIMING` JSON records.
- [`tests/v1/cudagraph/test_cudagraph_dispatch.py`](tests/v1/cudagraph/test_cudagraph_dispatch.py): adds a case for separate SD and non-SD full-graph capture and dispatch.

### Start a server

Run from an environment with **this checkout** installed. For a source
installation, follow the [source installation guide](docs/getting_started/installation/gpu.cuda.inc.md)
and install this repository, rather than the package published on PyPI. Use
a compatible target model and draft model. For example, with EAGLE3 and the
V1 model runner:

```bash
VLLM_USE_V2_MODEL_RUNNER=0 vllm serve /path/to/target-model \
  --served-model-name target \
  --max-num-seqs 256 \
  --speculative-config '{
    "method": "eagle3",
    "model": "/path/to/eagle3-draft-model",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [
      [1, 64, 3],
      [65, 128, 1],
      [129, 256, 0]
    ]
  }'
```

Each schedule entry is `[start_batch_size, end_batch_size, K]`, with inclusive
bounds. `K` is capped by `num_speculative_tokens`. Here, batch sizes 1–64 use
three draft tokens, 65–128 use one, and 129–256 use none. Set
`--max-num-seqs` to cover the concurrency you intend to use. Omit
`num_speculative_tokens_per_batch_size` for a fixed draft length.

For DFlash or DSpark, replace the speculative configuration in the command
above and select the model runner:

| Method | Example runner | Configuration fields to change |
| --- | --- | --- |
| DFlash | `VLLM_USE_V2_MODEL_RUNNER=0` | `"method": "dflash"`, `"model": "/path/to/dflash-draft-model"`, `"num_speculative_tokens": 15` |
| DSpark | `VLLM_USE_V2_MODEL_RUNNER=1` | `"method": "dspark"`, `"model": "/path/to/dspark-draft-model"`, `"num_speculative_tokens": 7` |

The draft length is checkpoint-specific. Adjust the batch-size schedule so
each K is at most that length. The draft model must provide the configuration
and special token IDs required by its method; changing `method` alone does
not convert an EAGLE3 checkpoint into a DFlash or DSpark checkpoint.

### Switch SD at runtime

An SD-configured server starts with SD enabled. Send either request to the
same server while it is running:

```bash
curl -X POST http://127.0.0.1:8000/v1/engine/speculative_decoding \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false}'

curl -X POST http://127.0.0.1:8000/v1/engine/speculative_decoding \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true}'
```

A configured engine returns, for example,
`{"status":"success","speculative_decoding_enabled":false}`. Without a
`--speculative-config`, the endpoint returns `status: "ignored"`. If the
server uses `--api-key`, add `-H 'Authorization: Bearer YOUR_API_KEY'` to
each request. The switch affects the next scheduling iterations; it does not
retroactively change work already scheduled.

For overhead comparisons, `K=0` in the batch-size schedule keeps the SD
configuration and runtime switch enabled but produces no draft tokens. On
the V1 runner, the drafter may still run a prefill forward pass to keep its
KV cache in sync; the V2 runner skips draft proposal when the selected K is
zero. Calling the endpoint with `enabled: false` explicitly puts the engine
on its non-SD scheduling path and skips draft proposal. Compare these with a
server started without `--speculative-config` if you need a separate
baseline.

### CUDA graph behavior and limits

With an SD-configured engine, eligible uniform single-token decode batches
can use the extra non-SD `FULL` CUDA graphs. The largest captured batch size
is bounded by `--max-num-seqs`, `--max-num-batched-tokens`, and
`max_cudagraph_capture_size`; with limits of at least 256, the additional
capture set includes batch size 256. Capturing extra graphs consumes GPU
memory and increases startup time. Mixed batches, prefill, and batches beyond
the captured range may use piecewise graphs or eager execution.

For dynamic SD on V1, `FULL_AND_PIECEWISE` keeps the extra single-token full
graphs and routes variable-length verification through piecewise graphs.
Other V1 full-graph modes may be changed to `PIECEWISE` at startup for
reliability. V2 can select a full graph for eligible single-token decode
while avoiding a full graph for variable-length verification.

The upstream dynamic SD limitation with data parallelism still applies:
when data parallel size exceeds one, vLLM disables the batch-size schedule
and falls back to the fixed `num_speculative_tokens` value.

To log draft and verification timing for DFlash or DSpark, add
`"log_draft_verify_time": true` to `--speculative-config`. This synchronizes
the GPU at phase boundaries and changes the workload's timing; leave it off
for throughput measurements.

Local launch scripts and datasets used during development are not tracked in
this branch. Replace the placeholder model paths above with your own files.

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)
