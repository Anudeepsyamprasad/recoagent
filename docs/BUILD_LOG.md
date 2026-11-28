# Build log

Format: time (IST) | decision | why | what changed.

- 2026-11-05 | Project kickoff | Shortlisted for Razorpay AI Builder; form needs an agent project | Plan agreed, repo scaffolded
- 2026-11-05 | Stay on custom tool-use loop with replay cassettes | Transparent, testable, free CI and demo | Architecture fixed
- 2026-11-05 | Schemas + seeded generator | Planted 8 exception types and 4 benign near-misses with ground truth, so precision and recall are measurable | schemas.py, generate.py, tests
- 2026-11-05 | Ingest + deterministic matcher | Rules close clean orders; exceptions carry factual signals, not categories (root cause is the agent's job) | ingest.py, matcher.py, config.py
- 2026-11-06 | LLM client, tools, agent loop | Record/replay cassettes; no forced tool_choice (current models reject it); setup errors stop the run, transient errors become per-exception findings | llm.py, tools.py, agent.py, audit.py, cli.py
- 2026-11-06 | Policy, ledger, eval, CI gate | Money actions always need a human; >Rs10,000 needs the amount typed back; gate fails on unrecorded prompt changes | policy.py, executor.py, eval.py, eval_gate.py, ci.yml
- 2026-11-06 | Held-out seed 7 and Haiku comparison | Check the prompt was not tuned to seed 42; compare cost | Seed 7 24/24 on Sonnet and Haiku; Haiku about 18x cheaper; kept Sonnet as default (thin evidence, re-record cost)
- 2026-11-06 | Streamlit demo, deployed in replay mode | A reviewer can try it with no key and no cost | app/streamlit_app.py, asp-recoagent.streamlit.app
- 2026-11-07 | Video, README, form submitted | Submission ahead of the deadline | README with real numbers and limits
- 2026-11-25 | Real data: Olist over Indian or synthetic sets | No real Indian order-and-payment data is public; Olist has separate orders and payments | docs/REAL_DATA.md
- 2026-11-28 | Work on a branch, feature/real-data | Keep the submitted version on main untouched; explain the change as one pull request | Branch and draft PR
- 2026-11-28 | Split payments are not duplicates | Real data had 2,903 orders paid in parts; the old rule would have flagged all of them | matcher.py, tests
- 2026-11-28 | Skip refund and settlement checks when the data has none | Olist has neither; flagging every order as "settlement missing" would be false | ingest.py, matcher.py, tools.py
- 2026-11-28 | Currency line only for non-rupee cases | Keeps every existing recording valid, so CI stays green | agent.py, schemas.py
- 2026-11-28 | Human review instead of an answer key | Real data has no ground truth; a rubric and honest counts instead | review.py, docs/REAL_DATA.md
- 2026-11-28 | Real-data run on claude-haiku-5-5 | Same model choice as the synthetic cost comparison; cheap enough to rerun | 50 exceptions, 134 calls, $0.09, recordings committed
- 2026-11-28 | Human review of 20 findings | Spread across all four problem types, judged against docs/REAL_DATA.md | 19 right, 0 wrong, 1 unsure; reports/real_data.md
- 2026-11-28 | "Real data" option in the demo, second app from this branch | Show real results without changing the submitted demo on main | app/streamlit_app.py, asp-recoagent-realdata.streamlit.app
