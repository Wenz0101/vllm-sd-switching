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

This branch is based on `v0.26.0-original` and adds runtime control of
speculative decoding (SD). The upstream vLLM introduction and documentation
continue below. To inspect the exact source changes, run
`git diff v0.26.0-original...sd-switch`.

### Which branch should I use?

| Capability | `v0.26.0-original` | `sd-switch` |
| --- | --- | --- |
| Code base | Unmodified vLLM snapshot at commit `568afb3a13` | The same snapshot plus this fork's SD switching changes |
| Start with or without SD | Choose `--speculative-config` when starting the server | Same startup choice |
| Batch-size-dependent draft length | Supports `num_speculative_tokens_per_batch_size`, including `K=0` | Keeps that schedule and connects it to the runtime switch |
| Change SD state while serving | No `/v1/engine/speculative_decoding` endpoint | Server-wide `enabled: true/false` endpoint; applies from a later scheduler iteration |
| Non-SD decode within an SD-configured server | No separately captured non-SD single-token graphs from this fork | Captures and selects extra non-SD CUDA graphs for eligible decode batches |
| DFlash and DSpark experiments | Original model and draft handling | Additional runtime-switch, zero-K graph-capture, model-layer, and optional timing changes described below |

Use `v0.26.0-original` as the unchanged code baseline and `sd-switch` for
experiments that change SD state without restarting the server. Install the
branch you intend to run in the serving environment. The endpoint documented
below exists only on `sd-switch`.

### Changes from the original branch

| Area | Change and purpose |
| --- | --- |
| Runtime switch | Adds `POST /v1/engine/speculative_decoding` with `{"enabled": true/false}`. The engine applies the new state to future scheduler iterations, so an existing request can move between SD and ordinary decoding without restarting the server. This is a **server-wide** switch. |
| Scheduler and workers | Carries the switch state with each scheduled iteration; when disabled, it stops scheduling speculative tokens and lookahead slots, clears stale draft tokens, and skips draft generation. Both the V1 and V2 model runners handle the disabled path. |
| Dynamic draft length | Integrates the existing upstream `num_speculative_tokens_per_batch_size` setting with the switch. The scheduler selects `K` from the current batch size; `K=0` produces no speculative tokens while the runtime switch remains enabled. |
| CUDA graphs | Separately captures single-token, non-SD decode graphs in an SD-configured engine and dispatches eligible non-SD iterations to them. Dynamic verification lengths use piecewise graphs where required. The V2 capture path skips invalid zero-query draft graphs when the schedule selects `K=0`. |
| DFlash and DSpark | Adjusts draft graph capture and model layer handling so these methods can use the runtime switch and dynamic `K` path. |
| Timing | Adds optional `log_draft_verify_time` for DFlash and DSpark. It logs `SPEC_DECODE_TIMING` JSON records for draft and verification phases; GPU synchronization makes these measurements intrusive. |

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
