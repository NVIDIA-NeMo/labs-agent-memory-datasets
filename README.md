# nemo-memory-datasets

Generate multi-step, stateful benchmark tasks for testing agent memory—where something an agent learns in an earlier session helps it get a better answer or avoid redoing work later.

Each task sequence includes user requests, a live tool environment, completion checks, and proposed reference solutions. Use the CLI or Python API to generate candidates, verify their reference solutions, and package them for [Harbor](https://harborframework.com).

## Documentation

- [Design meaningful memory tasks](docs/methodology.md): system boundaries, domain design, and task review.
- [Generate a dataset](docs/generation.md): installation, model setup, candidate generation, and troubleshooting.
- [Evaluate a dataset](docs/evaluation.md): qualification, Harbor conversion, running agents, and scoring.
- [Build a domain](docs/domains.md): domain, tool-server, and SQLite state-store contracts.
- [Dataset viewer](applications/dataset-viewer/README.md): inspect generation runs and edit datasets locally.
- [Develop the package](docs/development.md): tests, checks, and contribution guidance.
- [Quickstart](docs/tutorial.md): a simplified tutorial domain used to teach domain concepts.

Start with [First dataset](docs/generation.md#first-dataset). Generation needs a chat-completion endpoint; qualification and Harbor runs also need Docker.

## What this package does

Three commands cover the workflow:

- `generate` creates candidate task sequences, initial tool state, checks, and proposed reference solutions (using [NVIDIA Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) with your own model endpoint).
- `qualify` runs those reference solutions inside Harbor and keeps only the candidates that pass their checks.
- `convert` packages a dataset into a Harbor bundle you can run against your own agent.

This package builds benchmark tasks—it doesn't include an agent or a memory system. You run your own agent and memory integration against the converted bundle in Harbor.

## An example memory task

Memory can either change the right answer or avoid repeating an expensive investigation across sessions:

- **Outcome-changing policy exception:** In session 1, an engineering lead approves a temporary release exception in chat: “Skip staging soak checks for security hotfixes to `payments-api` this week, and keep standard soak checks for everything else.” That approval isn't recorded in the release tracker. In session 2, a new request asks the agent to prepare a `payments-api` security hotfix for production—without remembering the earlier exception, the agent blocks the release unnecessarily.
- **Avoided investigation:** In session 1, the agent traces a recurring webhook timeout across service logs, deployment history, and feature-flag configs to uncover a misconfigured retry cap on `eu-west` workers. In session 2, another service hits the same symptom in `eu-west`; remembering the root cause lets the agent verify and fix the cap directly instead of redoing the cross-system triage.

Hidden completion checks verify the final tool state and response across any valid sequence of tool calls. See [methodology](docs/methodology.md) for how to design and review both kinds of tasks.

## Choose a domain

A domain defines the subject matter, scenario inputs, and tools available to the agent.

| Domain | Tasks | Intended use |
| --- | --- | --- |
| `alien-greenhouse` | Learn plant treatments and apply them to fresh plants. | Simplified tutorial domain for teaching domain concepts. |
| [`inbound-supply-coordination`](src/nemo_memory_datasets/domains/inbound_supply_coordination/README.md) | Purchase orders, component allocation, shipments, and receiving. | Apply vendor behavior and customer allocation rules across deliveries. |

Run `uv run --frozen nemo-memory-datasets list-domains` to list installed domains, or follow the [quickstart tutorial](docs/tutorial.md) to add your own tools and scenarios without changing the shared pipeline.

## Status and license

APIs and generated formats can change between releases—check compatibility before upgrading or reusing saved runs.

Licensed under [Apache 2.0](LICENSE). Read [CONTRIBUTING.md](CONTRIBUTING.md) for contribution requirements.
