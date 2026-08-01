<div align="right"><sub><b>English</b>&nbsp;&nbsp;⇄&nbsp;&nbsp;<a href="./README.md">简体中文</a></sub></div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
    <img src="./assets/hero-light.svg" width="880" alt="LedgerMem — memory-influence ledger: retrieval attribution for agent memory via leave-one-out replay ablation">
  </picture>
</p>

<p align="center"><sub>Leave-one-out replay ablation that proves, turn by turn, which memory rows actually changed your agent's action — turning a write-only black-box store into a trustworthy, prunable memory-influence ledger.</sub></p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://github.com/SuperMarioYL/ledgermem/releases"><img src="https://img.shields.io/github/v/release/SuperMarioYL/ledgermem?sort=semver" alt="Release"></a>
  <a href="https://github.com/SuperMarioYL/ledgermem/actions/workflows/ci.yml"><img src="https://github.com/SuperMarioYL/ledgermem/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB.svg" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/Coding%20Agent-memory%20debug-5E5CE6.svg" alt="Coding Agent memory debug">
  <img src="https://img.shields.io/badge/Agent-provenance-10A37F.svg" alt="Agent provenance">
</p>

**Your agent stores thousands of "memories" — but nobody can answer which one ever changed a single output.** LedgerMem gives you per-row causal evidence from one real captured turn plus N leave-one-out replays.

## Table of contents

- [Architecture](#architecture)
- [Why this exists](#why-this-exists)
- [Install](#install)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Demo](#demo)
- [Configuration](#configuration)
- [Pricing & commercialization](#pricing--commercialization)
- [Roadmap](#roadmap)
- [vs claude-mem](#vs-claude-mem)
- [License](#license)

<h2 id="architecture"><img src="https://api.iconify.design/tabler:topology-star-3.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Architecture</h2>

A single Python package, one process, one on-disk SQLite file. No server, no daemon. Capture one turn → run a baseline plus one leave-one-out replay per row (temp 0 / fixed seed) → persist each row's influence delta to SQLite → read it in a TUI and list the dead rows you can prune.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/atlas-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/atlas-light.svg">
    <img src="./assets/atlas-light.svg" width="880" alt="Architecture: capture a turn → leave-one-out replay ablation → SQLite ledger → TUI / prune">
  </picture>
</p>

The owned primitive is **retrieval-attribution**: a causal binding from an output span / tool-call to the memory rows that were both *retrieved* and *causally used* — proven by intervention (replay with the row removed), not by similarity. Existing tools log retrieval *hits*; LedgerMem proves retrieval *influence*.

<h2 id="why-this-exists"><img src="https://api.iconify.design/tabler:help-circle.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Why this exists</h2>

A developer running **Claude Code** / Cursor / Codex with a persistent memory layer (claude-mem, mem0, …) opens their store, sees thousands of "captured" rows, and has no way to answer *"which of these has ever changed a single output?"* So they can't prune dead weight, can't debug a bad answer back to a bad memory, and can't justify the store's growing token cost. Today's tools log retrieval *hits* (was a row fetched) but never *influence* (did fetching it change anything). LedgerMem closes that causal gap: every turn ships a ledger of which rows earned their retrieval, and the long tail of never-influential rows becomes visibly, mechanically prunable.

It is model- and harness-agnostic: replay hits any OpenAI-compatible endpoint, so it works with **Claude Code** / Cursor / Codex and naturally with the domestic-model-backed agents (DeepSeek / Qwen / Kimi / GLM) common in the zh dev ecosystem. This is the black-box memory of any **Coding Agent** made legible — it is not a localized clone of anything; the value is the language-neutral ablation algorithm. The core unmet need is **Agent** memory provenance, and LedgerMem is the retrieval-attribution primitive that owns it.

The evidence chain that motivated it: [claude-mem](https://github.com/thedotmack/claude-mem) is at 85k★ (the black-box store is now mainstream infrastructure), PMB's "shows if it is used" Show HN proves proof-of-use is already a *headline* pitch, and temp-0/fixed-seed decoding finally makes counterfactual replay deterministic enough to attribute causally. The `everything-claude-code` and `DeepSeek-TUI` communities are exactly the Coding-Agent memory-debugging audience this plugs into.

<h2 id="install"><img src="https://api.iconify.design/tabler:download.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Install</h2>

```bash
pip install ledgermem        # or: uv tool install ledgermem
```

> Requires Python 3.12+. Run `ledgermem --help` to confirm the install.

<h2 id="quickstart"><img src="https://api.iconify.design/tabler:rocket.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Quickstart</h2>

From a cold clone to the shock number in three commands:

```bash
export LEDGERMEM_BASE_URL="https://api.openai.com/v1"   # any OpenAI-compatible endpoint
export LEDGERMEM_API_KEY="sk-..."                       # your key, your spend
ledgermem replay tests/fixtures/sample_turn.jsonl --seed 42 --temp 0
```

`replay` runs a baseline plus one leave-one-out replay per row, then prints the screenshot-able shock number:

<details><summary>sample output</summary>

```text
Turn #1 — 7 retrieved rows ablated
  noise floor: 0.0000 (mean 0.0000, spread 0.0000, 3 baseline samples)
  causal: 2  inert: 5  unresolved: 0

5 of 7 retrieved rows never mattered on this turn.

  ledger written to ledger.db
  open it: ledgermem ledger --ledger ledger.db --turn 1
  list inert rows: ledgermem prune --ledger ledger.db --turn 1 --dry-run
```

</details>

Then `ledgermem ledger` opens the TUI and `ledgermem prune --dry-run` lists the rows you can safely drop.

<h2 id="usage"><img src="https://api.iconify.design/tabler:terminal-2.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Usage</h2>

LedgerMem has four subcommands along one chain — capture → replay → read → prune:

```bash
# 1) Capture one turn into the ledger (or hand-transform a claude-mem export.json / mem0 get_all() dump to JSONL)
ledgermem capture ./turn.jsonl --ledger run.db --source claude-mem

# 2) Baseline + full leave-one-out ablation; persist to SQLite and print the shock number
ledgermem replay ./turn.jsonl --ledger run.db --seed 42 --temp 0 --baseline-samples 3

# 3) Open the Textual memory-influence ledger TUI (press i for inert-only, a for all, q to quit)
ledgermem ledger --ledger run.db --turn 1

# 4) List the inert row ids you could drop (v0.1 is --dry-run only: it reports, it never writes back)
ledgermem prune --ledger run.db --turn 1 --dry-run
```

**Hand-transforming memory rows.** From claude-mem's `export.json`: for each `observations[]` row take `text` (falling back to `narrative`); `summaries[]` rows have no `text`/`narrative`, so select/concatenate `request`/`investigated`/`learned`/`completed`/`next_steps`/`notes` (a `text`-only mapping silently drops every summary); `facts`/`concepts` are JSON-encoded strings, not arrays, so `json.loads` them and guard `null`. From mem0's `get_all().results[]`, take each item's `memory`. See [`tests/fixtures/`](./tests/fixtures/) for examples.

The `MemoryAdapter` protocol (`ledgermem/adapters/base.py`) is the one extension seam: v0.1 ships the generic JSONL adapter; native claude-mem / mem0 adapters land in v0.2.

<h2 id="demo"><img src="https://api.iconify.design/tabler:photo.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Demo</h2>

![LedgerMem demo](assets/demo.gif)

> The GIF above is rendered offline by [`docs/demo.tape`](./docs/demo.tape) (a [vhs](https://github.com/charmbracelet/vhs) script): it starts a stdlib-only mock OpenAI-compatible endpoint ([`docs/mock_endpoint.py`](./docs/mock_endpoint.py)), so the whole demo needs **no network and no live LLM**. `.github/workflows/demo.yml` (manual dispatch) re-renders and commits it.

<h2 id="configuration"><img src="https://api.iconify.design/tabler:adjustments.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Configuration</h2>

The replay endpoint is configured via environment variables or the trace's `endpoint` field; CLI flags override both:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `LEDGERMEM_BASE_URL` | env | `https://api.openai.com/v1` | OpenAI-compatible endpoint root (`.../v1`) |
| `LEDGERMEM_API_KEY` | env | none | Endpoint auth key (your key, your spend) |
| `LEDGERMEM_MODEL` | env | endpoint default | Model name used for replay |
| `--seed` | flag | `42` | Fixed decoding seed for reproducible replay |
| `--temp` | flag | `0.0` | Sampling temperature (0 = greedy) for determinism |
| `--baseline-samples` | flag | `3` | How many baseline replays estimate the noise floor |
| `--ledger` | flag | `ledger.db` | SQLite ledger file to read/write |

<h2 id="pricing--commercialization"><img src="https://api.iconify.design/tabler:credit-card.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Pricing & commercialization</h2>

The self-hosted CLI / TUI is open source — it proves the primitive works and earns the audience. **The paid surface is for teams**: when a *shared* memory store is written by many people, dead rows become a collective, recurring cost, and "why did the agent do that?" becomes a blame-assignment problem.

| Tier | For | Price (estimate) | What you get |
|---|---|---|---|
| **OSS self-hosted** | Solo developers | Free & open source | The ablation/attribution algorithm, the TUI, the JSONL adapter |
| **Hosted team tier** | Teams of 3+ | **$29/seat/mo** (min 3 seats) or **$199/mo** flat for a small team | Batched replay of many traces on managed compute, a cross-team dead-row cost dashboard, native claude-mem / mem0 adapters, CI "proof-of-use" reports |
| **Metered replay** | On top of the team tier | ~**$0.02 per ablation-turn** | Runs against your own endpoint (your key, your spend — we never resell tokens) |
| **Vendor licensing / integration** | Memory-layer vendors | Contact | A fixed-fee integration + adapter engagement for a vendor who wants a "proof-of-use" badge |

Billing runs on Stripe (seats + metered usage) and the hosted replay worker hits the customer's own OpenAI-compatible endpoint, so we never resell tokens. The hosted team tier is deliberately **not built yet** — v0.1 exists to prove the primitive and earn the audience first.

<h2 id="roadmap"><img src="https://api.iconify.design/tabler:map-2.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Roadmap</h2>

- [x] **m1 — replay-determinism falsifier**: prove the leave-one-out delta is separable from decoding noise on one real captured turn
- [x] **m2 — ablation ledger**: capture a turn, run full leave-one-out ablation, persist per-row influence deltas to SQLite
- [x] **m3 — ledger TUI**: Textual per-turn memory-influence ledger UI + `ledgermem ledger` / `prune`
- [ ] Native claude-mem / mem0 adapters (no hand-transform)
- [ ] Hosted team tier: shared-store dead-row cost dashboard + a CI "proof-of-use" gate
- [ ] `token_logprob` / `tool_call_diff` delta kinds (v0.1 defaults to `edit_distance`)

<h2 id="vs-claude-mem"><img src="https://api.iconify.design/tabler:git-compare.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> vs claude-mem</h2>

Honest positioning — [claude-mem](https://github.com/thedotmack/claude-mem) (85k★) does capture-and-inject extremely well and at scale, and that is the substrate LedgerMem rides on; LedgerMem only adds the causal-attribution layer it has no incentive to build.

| Capability | LedgerMem | claude-mem |
|---|:---:|:---:|
| Capture + inject memory (at scale) | — | ✓ |
| Retrieval by embedding similarity | — | ✓ |
| Log retrieval **hits** | partial | ✓ |
| Leave-one-out replay proving **causal influence** | ✓ | — |
| Flag prunable dead rows per turn | ✓ | — |
| temp-0/fixed-seed noise-floor confidence band | ✓ | — |

<h2 id="license"><img src="https://api.iconify.design/tabler:license.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> License</h2>

Apache-2.0 — see [LICENSE](./LICENSE). Found a bug or want a feature? File an [issue](https://github.com/SuperMarioYL/ledgermem/issues) or open a PR.

## Share this

```text
LedgerMem — the retrieval-attribution ledger for Coding Agent memory. Leave-one-out replay proves which stored rows actually changed the output; the rest are dead weight you can prune. https://github.com/SuperMarioYL/ledgermem
```

<p align="center"><sub><a href="./LICENSE">Apache-2.0</a> © 2026 SuperMarioYL</sub></p>
