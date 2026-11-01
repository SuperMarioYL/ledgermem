[English](README.en.md) | **简体中文**

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/hero-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/hero-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/hero-dark.svg">
  <img src="assets/presentation/hero-light.svg" width="1000" alt="捕获记忆行与问题，逐行留出后重放，并用带噪声参考的输出差异记录影响。">
</picture>

**捕获记忆行与问题，逐行留出后重放，并用带噪声参考的输出差异记录影响。**

`v0.10.0` · `Python 3.12+` · [Apache-2.0](LICENSE)

[Website](https://ledgermem.lei6393.com) · [Demo record](docs/demo-results.json)

## 为什么使用

记忆被检索不等于它影响了这次输出。LedgerMem 保留一轮的输入和记忆行，再比较基线与留一重放，让你检查哪些变化值得继续追踪。结论只针对指定问题、记忆集合、端点与指标，不能直接推导某条记忆在未来都没有用。

## 架构

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/architecture-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/architecture-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/architecture-dark.svg">
  <img src="assets/presentation/architecture-light.svg" width="1000" alt="adapter 将 JSONL、claude-mem 或 mem0 导出归一化成 Trace。ablation 多次运行基线估计噪声，再逐行留出；metrics 支持文本与工具调用等距离，store 保存轮次、记忆和影响记录，Textual TUI 用于查看，prune 只报告候选。">
</picture>

adapter 将 JSONL、claude-mem 或 mem0 导出归一化成 Trace。ablation 多次运行基线估计噪声，再逐行留出；metrics 支持文本与工具调用等距离，store 保存轮次、记忆和影响记录，Textual TUI 用于查看，prune 只报告候选。

源码入口：[ledgermem/cli.py](ledgermem/cli.py) · [ledgermem/capture.py](ledgermem/capture.py) · [ledgermem/ablation.py](ledgermem/ablation.py) · [ledgermem/metrics.py](ledgermem/metrics.py) · [ledgermem/adapters/jsonl.py](ledgermem/adapters/jsonl.py) · [ledgermem/adapters/claude_mem.py](ledgermem/adapters/claude_mem.py) · [ledgermem/store.py](ledgermem/store.py)

## 安装

需要 Python 3.12+ 与 uv。下方无需密钥；实际重放会按基线次数加每行消融次数调用配置的服务。

```bash
git clone https://github.com/SuperMarioYL/ledgermem.git
cd ledgermem
uv venv --python 3.12
uv pip install --python .venv/bin/python -e .
```

## 快速开始

读取自带的 claude-mem 导出并比较完整写在脚本中的合成输出。它验证适配器和距离判定，没有实际重放或模型因果归因。

```bash
.venv/bin/python examples/presentation-demo.py
```

完整输入与执行步骤见上方命令及 [Demo 记录](docs/demo-results.json)。

## 使用

```bash
.venv/bin/ledgermem capture tests/fixtures/sample_claude_mem_export.json --source claude-mem --ledger demo.db
.venv/bin/ledgermem ledger --ledger demo.db
```
实际 replay 接受一份 JSONL：一条 `kind=turn` 含 prompt，随后 `kind=row` 含 source、role、content。命令形状为 `ledgermem replay turn.jsonl --ledger run.db --baseline-samples 3 --ablation-samples 2`；也可以直接 `ledgermem replay <export> --source claude-mem|mem0`，复用 capture 的归一化加载（问题与端点来自旁车 `<export>.turn.json`）。`prune --ledger run.db --turn 1 --dry-run` 只列候选，不删除来源存储。

## 实际 Demo

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/process-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/process-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/process-dark.svg">
  <img src="assets/presentation/process-light.svg" width="1000" alt="读取自带的 claude-mem 导出并比较完整写在脚本中的合成输出。它验证适配器和距离判定，没有实际重放或模型因果归因。">
</picture>

### 归一化与判定

相同文本、端口变化与空输出经过同一组指标函数。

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

## 能力与接入

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/presentation/integrations-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/presentation/integrations-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/presentation/integrations-dark.svg">
  <img src="assets/presentation/integrations-light.svg" width="1000" alt="本项目处在记忆存储与模型调用之间的分析层：不替代原始记忆库，不自动为所有 Agent 捕获输入。原生适配器已实现，实际 replay 需要端点；离线示例只演示归一化和度量。">
</picture>

本项目处在记忆存储与模型调用之间的分析层：不替代原始记忆库，不自动为所有 Agent 捕获输入。原生适配器已实现，实际 replay 需要端点；离线示例只演示归一化和度量。



## 配置

`LEDGERMEM_BASE_URL`、`LEDGERMEM_API_KEY`、`LEDGERMEM_MODEL` 设置端点。`--seed=42` 与 `--temp=0` 请求稳定采样但不保证服务确定性。`--kind` 可选 edit_distance、token_set_jaccard、tool_call_diff、token_logprob；最后一种需要服务返回 logprobs，缺失时会报错。原生导出的旁车 `<export>.turn.json` 可提供问题与端点描述，不应存放密钥。

## 路线图与范围

当前已有原生适配器、多种指标、采样与 TUI。批量团队分析与托管执行仍是后续方向；自动删除记忆需要比单轮无变化更充分的证据。

- 指标中的 changed/inert 只描述给定重放条件，不证明普遍因果关系或安全可删除。
- 现有 GIF 使用 mock endpoint；其中输出不能作为真实模型实验结果。

## 许可证

[Apache-2.0](LICENSE)
