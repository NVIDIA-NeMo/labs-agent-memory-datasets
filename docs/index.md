# NeMo Memory Datasets

Generate multi-step, stateful benchmark tasks for testing agent memory—where something an agent learns in an earlier session helps it get a better answer or avoid redoing work later.

Each task sequence includes user requests, a live tool environment, completion checks, and proposed reference solutions. Use the CLI or Python API to generate candidates, verify their reference solutions, and package them for [Harbor](https://harborframework.com).

## Where to start

- [Design meaningful memory tasks](methodology.md): how to design and review cross-session memory tasks.
- [Quickstart](tutorial.md): a worked example using a runnable domain package.
- [Generate datasets](generation.md): installation, model setup, candidate generation, and troubleshooting.
- [Evaluate datasets](evaluation.md): qualification, Harbor conversion, running agents, and scoring.
- [Build domains](domains.md): domain, tool-server, and SQLite state-store contracts.
- [Develop the package](development.md): tests, checks, and contribution guidance.

Generation needs a chat-completion endpoint. Qualification and Harbor runs also need Docker.

## What this package does

Three commands cover the workflow:

- `generate` creates candidate task sequences, initial tool state, checks, and proposed reference solutions (using [NVIDIA Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) with your own model endpoint).
- `qualify` runs those reference solutions inside Harbor and keeps only the candidates that pass their checks.
- `convert` packages a dataset into a Harbor bundle you can run against your own agent.

This package is licensed under [Apache 2.0](../LICENSE). Read [CONTRIBUTING.md](../CONTRIBUTING.md) for contribution requirements.
