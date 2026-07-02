# vhs tape for LedgerMem — renders assets/demo.gif
# Runs fully OFFLINE: a stdlib mock OpenAI-compatible endpoint stands in for a
# live LLM (docs/mock_endpoint.py), so `ledgermem replay` produces a real shock
# number and `ledgermem ledger` shows the real per-row table without a network
# call or an API key.
#
# Render locally:  vhs docs/demo.tape
# Rendered in CI:  .github/workflows/demo.yml (workflow_dispatch)

Output assets/demo.gif

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 720
Set Padding 24
Set Theme "Catppuccin Mocha"
Set TypingSpeed 32ms

# --- start the offline mock endpoint in the background ---------------------
# The trace carries its own endpoint.base_url, which wins over env vars, so we
# point the demo trace at the local mock by rewriting that one field into a
# temp copy — everything else (rows, prompt) is the shipped fixture verbatim.
Hide
Type "python docs/mock_endpoint.py 8919 & sleep 1"
Enter
Type "export LEDGERMEM_MODEL=mock-model"
Enter
Type "sed 's#https://api.openai.com/v1#http://127.0.0.1:8919/v1#' tests/fixtures/sample_turn.jsonl > demo_turn.jsonl"
Enter
Type "rm -f demo.ledger.db; clear"
Enter
Show

# --- 1. the shock number ---------------------------------------------------
Type "# Attribute one captured agent turn — which retrieved memory rows mattered?"
Enter
Sleep 800ms
Type "ledgermem replay demo_turn.jsonl --ledger demo.ledger.db --seed 42 --temp 0"
Enter
Sleep 3s

# --- 2. open the memory-influence ledger -----------------------------------
Type "# Read the per-turn ledger: rows sorted by influence, inert rows are prune candidates"
Enter
Sleep 800ms
Type "ledgermem ledger --ledger demo.ledger.db | cat"
Enter
Sleep 3s

# --- 3. list the inert rows a dev could safely drop ------------------------
Type "ledgermem prune --ledger demo.ledger.db --dry-run"
Enter
Sleep 3s

# --- teardown --------------------------------------------------------------
Hide
Type "kill %1 2>/dev/null; rm -f demo.ledger.db demo_turn.jsonl"
Enter
Show
Sleep 500ms
