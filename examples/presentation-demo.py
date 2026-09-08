"""Inspect explicit synthetic output differences; no model is executed."""
import json
from dataclasses import asdict
from ledgermem.metrics import noise_floor, classify_delta
from ledgermem.adapters.jsonl import get_adapter
rows = get_adapter("claude-mem").load_rows("tests/fixtures/sample_claude_mem_export.json")
base = "Use port 8080."
floor = noise_floor([base, base, base])
results = {name: asdict(classify_delta(base, output, floor)) for name,output in {"same_output": base, "different_port": "Use port 9090.", "empty_output": ""}.items()}
print(json.dumps({"normalized_memory_rows":len(rows),"noise_floor":asdict(floor),"synthetic_comparisons":results},indent=2))
