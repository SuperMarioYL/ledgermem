**English** | [简体中文](README.md)

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/hero-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/hero-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/hero-dark.svg">
  <img src="assets/presentation/hero-light.svg" width="1000" alt="Capture memory rows and a question, replay with one row removed at a time and record output differences against a noise baseline.">
</picture>

**Capture memory rows and a question, replay with one row removed at a time and record output differences against a noise baseline.**

`v0.10.0` · `Python 3.12+` · [Apache-2.0](LICENSE)

[Website](https://ledgermem.lei6393.com) · [Demo record](docs/demo-results.json)

## Why use it

A retrieved memory is not necessarily influential on a particular output. LedgerMem retains a turn’s inputs and memory rows, then compares baselines with leave-one-out replays to reveal changes worth investigating. Conclusions apply to the selected question, memory set, endpoint and metric, not every future use of a memory.

## Architecture

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/architecture-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/architecture-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/architecture-dark.svg">
  <img src="assets/presentation/architecture-light.svg" width="1000" alt="Adapters normalize JSONL, claude-mem and mem0 exports into Trace. ablation samples the baseline to estimate noise and removes rows individually. metrics computes text and tool-call distances; store persists turns, rows and influences. A Textual TUI displays records and prune reports candidates.">
</picture>

Adapters normalize JSONL, claude-mem and mem0 exports into Trace. ablation samples the baseline to estimate noise and removes rows individually. metrics computes text and tool-call distances; store persists turns, rows and influences. A Textual TUI displays records and prune reports candidates.

Source entry points: [ledgermem/cli.py](ledgermem/cli.py) · [ledgermem/capture.py](ledgermem/capture.py) · [ledgermem/ablation.py](ledgermem/ablation.py) · [ledgermem/metrics.py](ledgermem/metrics.py) · [ledgermem/adapters/jsonl.py](ledgermem/adapters/jsonl.py) · [ledgermem/adapters/claude_mem.py](ledgermem/adapters/claude_mem.py) · [ledgermem/store.py](ledgermem/store.py)

## Install

Requires Python 3.12+ and uv. The example needs no key. Actual replay calls the configured service for baseline samples plus per-row ablation samples.

```bash
git clone https://github.com/SuperMarioYL/ledgermem.git
cd ledgermem
uv venv --python 3.12
uv pip install --python .venv/bin/python -e .
```

## Quickstart

Read the shipped claude-mem export and compare synthetic outputs written completely in the script. This exercises the adapter and distance classifications, without actual replay or model causal attribution.

```bash
.venv/bin/python examples/presentation-demo.py
```

Complete inputs and execution steps are included in the commands above and the [demo record](docs/demo-results.json).

## Usage

```bash
.venv/bin/ledgermem capture tests/fixtures/sample_claude_mem_export.json --source claude-mem --ledger demo.db
.venv/bin/ledgermem ledger --ledger demo.db
```
Actual replay accepts JSONL with one `kind=turn` containing prompt, followed by `kind=row` records containing source, role and content. Use `ledgermem replay turn.jsonl --ledger run.db --baseline-samples 3 --ablation-samples 2`, or pass the native export directly with `ledgermem replay <export> --source claude-mem|mem0` (the question and endpoint come from the `<export>.turn.json` sidecar); `prune --ledger run.db --turn 1 --dry-run` lists candidates without deleting source storage.

## Recorded demo

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/process-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/process-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/process-dark.svg">
  <img src="assets/presentation/process-light.svg" width="1000" alt="Read the shipped claude-mem export and compare synthetic outputs written completely in the script. This exercises the adapter and distance classifications, without actual replay or model causal attribution.">
</picture>

### Normalize and classify

Identical text, a changed port and empty output pass through the same metric functions.

```text
$ .venv/bin/python examples/presentation-demo.py
{
  "normalized_memory_rows": 4,
  "noise_floor": {
    "mean": 0.0,
    "spread": 0.0,
    "value": 0.02,
    "samples": 3
  },
  "synthetic_comparisons": {
    "same_output": {
      "delta_score": 0.0,
      "verdict": "unchanged",
      "confidence": 0.0,
      "floor": 0.02,
      "kind": "edit_distance"
    },
    "different_port": {
      "delta_score": 0.14285714285714285,
      "verdict": "changed",
      "confidence": 0.11561000503528496,
      "floor": 0.02,
      "kind": "edit_distance"
    },
    "empty_output": {
      "delta_score": 1.0,
      "verdict": "degenerate",
      "confidence": 0.0,
      "floor": 0.02,
      "kind": "edit_distance"
    }
  }
}
```

## Capabilities and integration

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/integrations-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/integrations-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/integrations-dark.svg">
  <img src="assets/presentation/integrations-light.svg" width="1000" alt="This is an analysis layer between memory storage and model calls. It does not replace the memory store or automatically capture every agent. Native adapters are implemented. Actual replay needs an endpoint; the offline example demonstrates normalization and metrics.">
</picture>

This is an analysis layer between memory storage and model calls. It does not replace the memory store or automatically capture every agent. Native adapters are implemented. Actual replay needs an endpoint; the offline example demonstrates normalization and metrics.



## Configuration

`LEDGERMEM_BASE_URL`, `LEDGERMEM_API_KEY` and `LEDGERMEM_MODEL` configure the endpoint. `--seed=42` and `--temp=0` request stable sampling without guaranteeing determinism. `--kind` accepts edit_distance, token_set_jaccard, tool_call_diff and token_logprob; the last requires returned logprobs and fails when absent. A native export’s `<export>.turn.json` sidecar supplies the question and endpoint metadata, never a key.

## Roadmap and scope

Native adapters, multiple metrics, sampling and TUI are implemented. Batch team analysis and hosted execution remain future directions. Automatic memory deletion needs stronger evidence than an unchanged output on one turn.

- Changed/inert labels describe selected replay conditions, not universal causality or safe deletion.
- The existing GIF uses a mock endpoint; its output is not a real-model experiment.

## License

[Apache-2.0](LICENSE)
