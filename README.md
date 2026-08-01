<div align="right"><sub><a href="./README.en.md">English</a>&nbsp;&nbsp;⇄&nbsp;&nbsp;<b>简体中文</b></sub></div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
    <img src="./assets/hero-light.svg" width="880" alt="LedgerMem — 记忆影响力账本：用留一法重放消融为智能体记忆做检索归因">
  </picture>
</p>

<p align="center"><sub>用留一法重放消融，逐轮证明哪些记忆行真正改变了智能体的动作——把只写不读的黑盒存储变成一份可信、可裁剪的记忆影响力账本。</sub></p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://github.com/SuperMarioYL/ledgermem/releases"><img src="https://img.shields.io/github/v/release/SuperMarioYL/ledgermem?sort=semver" alt="Release"></a>
  <a href="https://github.com/SuperMarioYL/ledgermem/actions/workflows/ci.yml"><img src="https://github.com/SuperMarioYL/ledgermem/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB.svg" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/Coding%20Agent-memory%20debug-5E5CE6.svg" alt="Coding Agent memory debug">
  <img src="https://img.shields.io/badge/Agent-provenance-10A37F.svg" alt="Agent provenance">
</p>

**你的智能体存了几千条"记忆"，但没人能回答：其中哪一条真的改变过一次输出？** LedgerMem 用一次真实捕获的对话轮 + N 次留一法重放，逐行给出因果证据。

## 目录

- [架构](#架构)
- [为什么需要它](#为什么需要它)
- [安装](#安装)
- [快速开始](#快速开始)
- [用法](#用法)
- [Demo](#demo)
- [配置](#配置)
- [付费与商业化](#付费与商业化)
- [路线图](#路线图)
- [对比](#对比-vs-claude-mem)
- [许可证](#许可证)

<h2 id="架构"><img src="https://api.iconify.design/tabler:topology-star-3.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 架构</h2>

单一 Python 包、单进程、一个磁盘上的 SQLite 文件。无服务器、无守护进程。捕获一轮 → 基线 + 逐行留一法重放（temp 0 / 固定 seed）→ 把每行的影响力 delta 落进 SQLite → TUI 阅读并列出可裁剪的死行。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/atlas-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/atlas-light.svg">
    <img src="./assets/atlas-light.svg" width="880" alt="架构：捕获对话轮 → 留一法重放消融 → SQLite 账本 → TUI / 裁剪">
  </picture>
</p>

核心原语是**检索归因（retrieval-attribution）**：把一段输出/工具调用因果绑定到那些**既被检索、又真正起作用**的记忆行——靠干预（把某行删掉重放）证明，而不是靠相似度猜测。现有工具记录检索"命中"，LedgerMem 证明检索"影响"。

<h2 id="为什么需要它"><img src="https://api.iconify.design/tabler:help-circle.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 为什么需要它</h2>

一个装了持久记忆层（claude-mem、mem0 等）的开发者，打开存储看到几千条"已捕获"的行，却无法回答"这里面哪些改变过哪怕一次输出？"——于是既不能裁掉死行、也不能把一个坏答案回溯到一条坏记忆、更无法为存储不断膨胀的 token 成本正名。今天的工具只记录检索**命中**（这行被取出了吗），从不记录**影响**（取出它改变了什么吗）。LedgerMem 补上这条因果链：每一轮都产出一份账本，标明哪些行挣到了它的检索位，那条长长的"从未起作用"的尾巴就变得可见、可机械裁剪。

它与模型、与 harness 无关：重放打到任意 OpenAI 兼容端点，因此天然适配 Claude Code / Cursor / Codex，也适配 zh 开发生态里常见的国产模型智能体（DeepSeek / Qwen / Kimi / GLM）。它不是任何东西的"中文版"——价值在于语言中立的消融算法本身。

<h2 id="安装"><img src="https://api.iconify.design/tabler:download.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 安装</h2>

```bash
pip install ledgermem        # 或者：uv tool install ledgermem
```

> 需要 Python 3.12+。运行 `ledgermem --help` 确认安装成功。

<h2 id="快速开始"><img src="https://api.iconify.design/tabler:rocket.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 快速开始</h2>

从冷克隆到看见"震撼数字"，三条命令：

```bash
export LEDGERMEM_BASE_URL="https://api.openai.com/v1"   # 任意 OpenAI 兼容端点均可
export LEDGERMEM_API_KEY="sk-..."                       # 你自己的 key，你自己的开销
ledgermem replay tests/fixtures/sample_turn.jsonl --seed 42 --temp 0
```

`replay` 会跑一次基线 + 每行一次留一法重放，然后打印那句可截图的震撼数字：

<details><summary>示例输出</summary>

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

然后 `ledgermem ledger` 打开 TUI，`ledgermem prune --dry-run` 列出可以安全裁掉的行 id。

<h2 id="用法"><img src="https://api.iconify.design/tabler:terminal-2.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 用法</h2>

LedgerMem 有四个子命令，围绕"捕获 → 重放 → 阅读 → 裁剪"这一条链路：

```bash
# 1) 把一轮捕获进账本（也可手工把 claude-mem export.json / mem0 get_all() 转成 JSONL）
ledgermem capture ./turn.jsonl --ledger run.db --source claude-mem

# 2) 基线 + 全量留一法消融，落库并打印震撼数字
ledgermem replay ./turn.jsonl --ledger run.db --seed 42 --temp 0 --baseline-samples 3

# 3) 打开 Textual 记忆影响力账本 TUI（按 i 只看死行、a 看全部、q 退出）
ledgermem ledger --ledger run.db --turn 1

# 4) 列出可安全裁剪的死行 id（v0.1 仅 --dry-run：只报告、不回写你的存储）
ledgermem prune --ledger run.db --turn 1 --dry-run
```

**手工转换记忆行**：claude-mem 的 `export.json` 里，`observations[]` 取 `text`（回退 `narrative`）；`summaries[]` 没有 `text`/`narrative`，需从 `request`/`investigated`/`learned`/`completed`/`next_steps`/`notes` 里拼接（只映射 `text` 会静默丢掉全部 summary）；`facts`/`concepts` 是 JSON 编码的字符串而非数组，需 `json.loads` 并对 `null` 做保护。mem0 的 `get_all().results[]` 取每项的 `memory`。更多示例见 [`tests/fixtures/`](./tests/fixtures/)。

`MemoryAdapter` 协议（`ledgermem/adapters/base.py`）是唯一的扩展点：v0.1 内置通用 JSONL 适配器，claude-mem / mem0 原生适配器计划在 v0.2 落地。

<h2 id="demo"><img src="https://api.iconify.design/tabler:photo.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> Demo</h2>

![LedgerMem demo](assets/demo.gif)

> 上面的 GIF 由 [`docs/demo.tape`](./docs/demo.tape)（一段 [vhs](https://github.com/charmbracelet/vhs) 脚本）离线渲染：它启动一个仅用标准库实现的 mock OpenAI 兼容端点（[`docs/mock_endpoint.py`](./docs/mock_endpoint.py)），因此整段演示**不需要联网、也不需要真实 LLM**。`.github/workflows/demo.yml`（手动触发）会重新渲染并提交这份 GIF。

<h2 id="配置"><img src="https://api.iconify.design/tabler:adjustments.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 配置</h2>

重放端点通过环境变量或 trace 里的 `endpoint` 字段配置，CLI 参数覆盖两者：

| 配置项 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `LEDGERMEM_BASE_URL` | env | `https://api.openai.com/v1` | OpenAI 兼容端点根（`.../v1`） |
| `LEDGERMEM_API_KEY` | env | 无 | 端点鉴权 key（你自己的 key、你自己的开销） |
| `LEDGERMEM_MODEL` | env | 端点默认 | 重放使用的模型名 |
| `--seed` | flag | `42` | 固定解码 seed，保证重放可复现 |
| `--temp` | flag | `0.0` | 采样温度（0 = 贪心），保证确定性 |
| `--baseline-samples` | flag | `3` | 跑几次基线来估计噪声地板 |
| `--ledger` | flag | `ledger.db` | 读写的 SQLite 账本文件 |

<h2 id="付费与商业化"><img src="https://api.iconify.design/tabler:credit-card.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 付费与商业化</h2>

自托管的 CLI / TUI 是开源的——它负责证明这个原语成立、并积累使用者。**付费面向的是团队**：当一个**共享**的记忆存储被多人写入时，死行就成了一项集体的、反复发生的成本，"这个动作为什么会发生"也变成了归因问题。

| 层级 | 面向 | 价格（预估） | 内容 |
|---|---|---|---|
| **OSS 自托管** | 个人开发者 | 免费开源 | 消融/归因算法、TUI、JSONL 适配器 |
| **团队托管版** | 3+ 人团队 | **$29 / 席位 / 月**（≥3 席）或 **$199 / 月**小团队包 | 托管算力上批量重放多条 trace、跨团队死行成本看板、claude-mem / mem0 原生适配器、CI "proof-of-use" 报告 |
| **按量重放** | 团队托管版之上 | 约 **$0.02 / 消融轮** | 打到你自己的端点（你的 key、你的开销，我们不转售 token） |
| **厂商授权 / 集成** | 记忆层厂商 | 洽谈 | 想要 "proof-of-use" 徽章的记忆层厂商的固定费集成 + 适配器 |

计费与云栈使用 Stripe Billing（席位 + 按量），托管重放 worker 打到客户自己的 OpenAI 兼容端点，因此我们从不转售 token。团队托管版尚未构建——v0.1 存在的意义是先证明原语、赢得受众。

<h2 id="路线图"><img src="https://api.iconify.design/tabler:map-2.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 路线图</h2>

- [x] **m1 — 重放确定性证伪**：在一轮真实捕获上证明留一法 delta 可与解码噪声分离
- [x] **m2 — 消融账本**：捕获一轮、跑全量留一法消融、把每行影响力 delta 落进 SQLite
- [x] **m3 — 账本 TUI**：Textual 逐轮记忆影响力账本 UI + `ledgermem ledger` / `prune`
- [ ] claude-mem / mem0 原生适配器（免手工转换）
- [ ] 团队托管版：共享存储死行成本看板 + CI "proof-of-use" 门禁
- [ ] `token_logprob` / `tool_call_diff` delta 类型（v0.1 默认 `edit_distance`）

<h2 id="对比-vs-claude-mem"><img src="https://api.iconify.design/tabler:git-compare.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 对比 vs claude-mem</h2>

诚实定位——[claude-mem](https://github.com/thedotmack/claude-mem)（85k★）在"捕获并注入"这件事上做得又好又规模化，那正是 LedgerMem 依附的底座；LedgerMem 只补它无意去做的那一层因果归因。

| 能力 | LedgerMem | claude-mem |
|---|:---:|:---:|
| 捕获 + 注入记忆（规模化） | — | ✓ |
| 按嵌入相似度检索 | — | ✓ |
| 记录检索**命中** | 部分 | ✓ |
| 留一法重放证明**因果影响** | ✓ | — |
| 逐行标出可裁剪的死行 | ✓ | — |
| temp-0/固定-seed 的噪声地板置信带 | ✓ | — |

<h2 id="许可证"><img src="https://api.iconify.design/tabler:license.svg?color=%230071E3&width=24" height="22" align="absmiddle" alt=""> 许可证</h2>

采用 Apache-2.0 许可证，见 [LICENSE](./LICENSE)。欢迎通过 [Issues](https://github.com/SuperMarioYL/ledgermem/issues) 反馈问题或提交 PR。

## Share this

```text
LedgerMem — the retrieval-attribution ledger for Coding Agent memory. Leave-one-out replay proves which stored rows actually changed the output; the rest are dead weight you can prune. https://github.com/SuperMarioYL/ledgermem
```

<p align="center"><sub><a href="./LICENSE">Apache-2.0</a> © 2026 SuperMarioYL</sub></p>
