# Architecture

```
CSV files ──► ingest.py ──► matcher.py ──► exceptions ──► agent.py + tools.py ──► findings
 (store,      load, check     plain rules      (facts,       Claude, read-only      (validated
  Razorpay,   every row,      close clean      not causes)   lookups, one answer    answer form)
  bank)       build lookups   records                        form, max 6 steps)         │
                                                                                         ▼
           eval.py / review.py ◄── audit.py ◄── executor.py (ledger) ◄── policy.py (rules in code)
           score vs answer key,    every event   queue, approve once,     money always needs a
           or human review         appended      never calls a real API   named human
```

| Module | Job |
|---|---|
| `schemas.py` | Shape of every record and of the AI's answer; the safe-action allow-list |
| `config.py` | Every threshold and limit in one place |
| `ingest.py` | Load CSVs, validate rows, build indexes; notes when refunds or settlements are absent |
| `matcher.py` | Join on order id, compare amounts, refunds, settlements; split payments are not duplicates |
| `tools.py` | Eight read-only lookups and the `submit_finding` schema |
| `agent.py` | Custom tool-use loop: step limit, nudge, validation bounce, injection scan, cost cap |
| `llm.py` | Live, record and replay modes; retries; cost tracking |
| `policy.py` | Ordered guardrails: block, approval queue, or auto-apply (safe fixes only) |
| `executor.py` | Idempotent local ledger with named approvals and double confirmation |
| `audit.py` | Append-only JSONL event log |
| `eval.py`, `eval_gate.py` | Scoring against ground truth; CI gate in replay mode |
| `review.py` | Human review and report for real data with no answer key |
| `data/generate.py`, `data/import_olist.py` | Synthetic data with planted problems; converter for real Olist data |
