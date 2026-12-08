# Documentation

Project documentation for **sec_research_agent**.

Use this directory for:

- Architecture decisions and rationale
- Runbooks for operations and incident response
- Onboarding guides
- Eval methodology, dataset provenance, judge alignment notes
- Governance docs — DASF mapping, data flow analysis (once governance patterns are applied)

Included:

- [`setup.md`](setup.md) — configuration guide: catalogs and grants, optional agent memory, prompts, CI/CD credentials, and the one-command bootstrap
- [`financebench-data.md`](financebench-data.md) — the FinanceBench filings, Vector Search index and evaluation datasets: provenance and licence, what the setup job creates, changing the corpus, re-running, clean-up, troubleshooting
- [`usage-tracking.md`](usage-tracking.md) — tag scheme, serverless usage policy setup, and a billing attribution query
- [`demo-bump-evaluation.md`](demo-bump-evaluation.md) — recorded walkthrough: evaluating a model or prompt bump against production, and how agent versions record their model and prompt
- [`supervisor-patterns.md`](supervisor-patterns.md) — routing across several agents with a supervisor

Keep the project [`README.md`](../README.md) focused on setup and deployment; everything deeper lives here.
