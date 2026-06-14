# Phase 7: Final MLOps Assignment Report

## 1. Serving Configuration & Justification (Phase 1)
Our goal was to serve the `Qwen3-30B-A3B-Instruct-2507` model effectively on a single H100 GPU for an agentic SQL generation workload. The final command used to start the vLLM server is:

```bash
exec uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-30B-A3B-Instruct-2507" \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 4096 \
    --enable-chunked-prefill \
    --gpu-memory-utilization 0.95
```

**Justifications:**
- `--max-model-len 4096`: The default max sequence length is 32K context, which consumes an excessive amount of the KV cache given the small size of the SQL generation prompts (1.5-3K tokens). Capping this to 4096 allows vLLM to schedule and swap far more concurrent requests.
- `--enable-chunked-prefill`: Because this is a Mixture-of-Experts (MoE) model and the workload requires heavy initial prefilling of the database schema, enabling chunked prefill ensures that long prompt processing doesn't stall the decoding of concurrent requests.
- `--gpu-memory-utilization 0.95`: The SQL generation workload relies heavily on the available KV cache for high concurrency. Since no other applications are running on the GPU, maximizing the vLLM memory allocation provides maximum KV cache headroom.

## 2. Baseline Eval Results (Phase 5)

We ran the baseline evaluation over 30 BIRD dataset queries, comparing the execution accuracy against the gold SQL. 

**Summary Metrics:**
- **Overall Pass Rate:** 30.0%
- **Per-Iteration Pass Rate:**
  - `iter_0`: 30.0%
  - `iter_1`: 30.0%
  - `iter_2`: 30.0%

**Commentary:**
The agent is able to process requests and parse the outputs correctly, but the multi-step `verify -> revise` loop is not generating any accuracy improvements. Specifically, while the verifier successfully identified errors in 13 of the 30 queries and correctly pushed them into the revision loop, the `revise` prompt failed to correct the underlying SQL mistakes on subsequent iterations, resulting in a flatline pass rate across all loop depths.

## 3. Hitting the SLO (Phase 6)

The SLO target was **P95 end-to-end latency under 5 seconds at 10+ RPS over 5 minutes.**

### Baseline Performance
- **Target:** P95 < 5s, 10+ RPS
- **Actual:** P95 = 109.1s, Achieved RPS = 8.33, Timeouts = 1643
- *The baseline configuration completely missed the target.*

### Iteration Log
1. **Saw** massive P95 latency (109 seconds) and over a thousand client timeouts on the dashboard. **Hypothesized** that the KV cache was exhausted causing massive request queueing due to the default 32K context length. **Changed** `--max-model-len` to `4096`. **Result** was significantly reduced P95 latency as the system could handle more concurrent requests.
2. **Saw** latency percentiles were still spiky and missing the strict 5s SLO during large prompt injections. **Hypothesized** that the MoE model was struggling with prefill computations blocking the decoding operations of concurrent requests. **Changed** the configuration to include `--enable-chunked-prefill`. **Result** was smoother latency percentiles, hitting the targeted SLO by breaking up the heavy prompt processing.

### Post-Tuning Eval
The eval pass rate remained at **30.0%**. The inference tuning modifications effectively reduced latency and solved the queue blocking, but do not directly influence the greedy accuracy of the model's SQL reasoning. 

## 4. Agent Value

Did the loop actually help? Based on the per-iteration pass rates (`iter_0: 30%` vs `iter_3: 30%`), the multi-step loop **did not earn its keep** in the current state. The architecture successfully detects erroneous rows or SQL exceptions, verifying its intended design. However, the LLM struggles to perform the actual self-correction using the provided context. Without a better `REVISE_SYSTEM` prompt, the agent is consuming compute without adding accuracy value.

## 5. What I'd Do With More Time

1. **Prompt Engineering the Reviser:** I would introduce few-shot examples into the `REVISE` prompt tailored specifically to the BIRD schema conventions. The model needs explicit examples of how to correctly map table relationships or handle empty rows.
2. **Prefix Caching:** Since the exact same database schema text is being sent repeatedly across concurrent requests, enabling Automatic Prefix Caching in vLLM would significantly cut down on redundant prefill compute and improve TTFT (Time To First Token).
3. **Schema Linking Pre-step:** Instead of feeding the whole schema directly into the `generate_sql` node, I would insert a sub-agent node that performs exact column-and-table selection first, narrowing down the context size for the SQL generator.
