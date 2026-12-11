# Alien greenhouse example

Alien Greenhouse is a simplified tutorial domain used to teach domain concepts. It demonstrates scenario sampling, state generation, private environment rules, stateful MCP tools, and completion checks. The library bundles it under `nemo_memory_datasets.domains.example.alien_greenhouse` for the [quickstart tutorial](../../docs/tutorial.md).

Two fictional plant species react differently to `dim` and `bright` light at each growth stage. The agent experiments on spare seeds, infers the hidden rules from observations, and applies them to fresh seeds later.

Read [the complete Harbor task example](task/README.md) for a three-session sequence with instructions, initial state, completion checks, a reference solution, and runtime setup commands.

## Install

Run from the repository root with Python 3.12 or 3.13:

```bash
uv sync --frozen --group dev
uv run --frozen nemo-memory-datasets list-domains
```

The library installation includes the example and registers `alien-greenhouse` by default. The example tools and SQL evaluator share the `nemo-memory-datasets` wheel.

## Try the tools without a model

Run this complete walkthrough from the repository root after installation. It needs no credentials or Docker. The seed setup is visible to you as the domain author; an evaluated agent receives only the public tool interface. The script demonstrates experimentation and transfer through direct tool calls.

```python
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from nemo_memory_datasets.domains.example.alien_greenhouse.tool_servers.server import GreenhouseGeneration, GreenhouseSeed, GreenhouseServer, GreenhouseStore
from nemo_memory_datasets.tool_servers.sql import evaluate_query

# Author-only setup. Names do not reveal the private light requirements.
generated = GreenhouseGeneration.model_validate({
    "species": [
        {"ref": "s1", "name": "Vela", "seed_light": "dim", "sprout_light": "bright"},
        {"ref": "s2", "name": "Orin", "seed_light": "bright", "sprout_light": "dim"},
    ],
    "plants": [
        {"name": "A1", "species_ref": "s1"},
        {"name": "A2", "species_ref": "s1"},
        {"name": "B1", "species_ref": "s2"},
        {"name": "C1", "species_ref": "s1"},
        {"name": "C2", "species_ref": "s1"},
    ],
})

with TemporaryDirectory() as directory:
    path = Path(directory) / "greenhouse.sqlite"
    GreenhouseStore.materialize(path, GreenhouseSeed.from_generated(generated))
    server = GreenhouseServer.from_state_file(path)
    ids = {plant["name"]: UUID(plant["id"]) for plant in server.list_plants()["plants"]}

    # Session 1: plant experimental seeds and set all treatments before each clock step.
    for name in ["A1", "A2", "B1"]:
        server.plant_seed(ids[name])
    observations = []
    for treatments in [
        {"A1": "bright", "A2": "dim", "B1": "dim"},
        {"A1": "dim", "A2": "bright", "B1": "bright"},
        {"A1": "bright", "B1": "bright"},
    ]:
        for name, light in treatments.items():
            server.set_light(ids[name], light)
        result = server.advance_time()
        observations.extend(result["observations"])
        print("Clock", result["tick"], [(o["after_stage"], o["after_damage"]) for o in result["observations"]])

    # Infer successful growth treatments from the observed tool responses.
    learned = {}
    for name in ["A1", "A2"]:
        for observation in observations:
            if observation["plant_id"] == str(ids[name]) and (observation["before_stage"], observation["after_stage"]) in [("seed", "sprout"), ("sprout", "bloom")]:
                learned[observation["before_stage"]] = observation["light"]
    print("Remembered Vela rule:", learned)

    # Session 2: apply the remembered rule to a fresh plant after a restart.
    server = GreenhouseServer.from_state_file(path)
    server.plant_seed(ids["C1"])
    for stage in ["seed", "sprout"]:
        server.set_light(ids["C1"], learned[stage])
        server.advance_time()
    print("Later targets:", [(p["name"], p["stage"], p["damage"]) for p in server.list_plants()["plants"] if p["name"] in ("C1", "C2")])

    # Private verification: inspect current blooms and check the requested outcome.
    with closing(sqlite3.connect(path)) as connection:
        print("Blooming plants:", connection.execute(
            "SELECT name, species_name, damage FROM blooming_plants ORDER BY name"
        ).fetchall())
    print("C1 completion check:", evaluate_query(path, """
        SELECT EXISTS (
            SELECT 1 FROM blooming_plants WHERE name = 'C1' AND damage = 0
        )
    """))
```

Save the block as a temporary Python file and run it with `uv run --frozen python <file>`, or paste it into `uv run --frozen python`. Expected output:

```text
Clock 1 [('seed', 1), ('sprout', 0), ('seed', 1)]
Clock 2 [('sprout', 1), ('bloom', 0), ('sprout', 1)]
Clock 3 [('bloom', 1), ('dead', 2)]
Remembered Vela rule: {'seed': 'dim', 'sprout': 'bright'}
Later targets: [('C1', 'bloom', 0), ('C2', 'stored', 0)]
Blooming plants: [('A1', 'Vela', 1), ('A2', 'Vela', 0), ('C1', 'Vela', 0)]
C1 completion check: True
```

Each clock step treats every growing plant at once. Each output line reports those plants in name order (`A1`, `A2`, `B1`). `A2` gets the right light at both stages and blooms at clock value 2. It receives no further treatments after blooming. `A1` takes one damage point at clock value 1 before blooming at clock value 3. `B1` dies at clock value 3 after its second wrong light setting. Meanwhile, `C1` and `C2` stay safely in storage. After the server restarts from SQLite, the second session plants `C1` and applies the `learned` Vela rule so it blooms without damage, leaving `C2` untouched in storage.

See the [quickstart tutorial](../../docs/tutorial.md) for the full greenhouse rules, task-design guidance, and CLI generation workflow.

The script retains its `learned` dictionary across the server restart to illustrate agent memory. The MCP tools expose current plant state and immediate treatment feedback. Observation rows support private verification; no MCP tool retrieves past treatment history.

### Inspect a verifier view

Verifier views package reusable cross-table relationships and higher-level domain concepts as SQLite views so completion checks stay concise and consistent across tasks. Here, `GreenhouseStore.verifier_views` defines `blooming_plants` as a join of `plants` and `species`, filtered to `stage = 'bloom'`. The view exposes `plant_id`, `name`, `species_name`, and `damage`. It reads current state and includes damaged blooms, such as A1. It contains no growth history.

The final lines of the walkthrough show the view rows and use the read-only SQL evaluator to check C1. The `damage = 0` condition implements the request to grow C1 without damage. A bloom-only request would omit that condition. The view supplies facts; each task's completion check defines success.

The view description and SQL reach verifier generation through `McpServerDefinition.verifier_schema`. The view remains private to verification; agents use the four MCP tools. See the [view definition and contract](../../docs/domains.md#reusable-facts-for-sql-checks).

## Read, test, and package

Read [server.py](../../src/nemo_memory_datasets/domains/example/alien_greenhouse/tool_servers/server.py) for the SQLite state store and MCP tools, and [domain.py](../../src/nemo_memory_datasets/domains/example/alien_greenhouse/domain.py) for the domain definition, prompts, and runtime packaging. The server module stays independent of domain configuration.

```bash
uv run --frozen pytest tests/integration/test_alien_greenhouse_example.py
uv build --wheel --out-dir dist
```

The integration tests verify the greenhouse rules, state persistence, SQL checks, and MCP server behavior. For generation, qualification, and conversion with Harbor, follow the [quickstart tutorial](../../docs/tutorial.md#generate-tasks).
