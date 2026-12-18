# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic runtime for the Alien Greenhouse tutorial domain."""

from typing import Literal, Self
from uuid import NAMESPACE_URL, UUID, uuid5

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import CheckConstraint, MetaData, String, UniqueConstraint
from sqlmodel import SQLModel, Field as ColumnField, select

from nemo_memory_datasets.tool_servers import (
    SqliteSeed,
    SqliteStateStore,
    SqliteView,
    StatefulMcpServer,
    index_by_ref,
    resolve_refs,
)

Light = Literal["dim", "bright"]
Stage = Literal["stored", "seed", "sprout", "bloom", "dead"]


class GreenhouseModel(SQLModel):
    metadata = MetaData()
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SpeciesBase(GreenhouseModel):
    name: str = Field(min_length=1)
    seed_light: Light = ColumnField(sa_type=String)
    sprout_light: Light = ColumnField(sa_type=String)


class SpeciesGeneration(SpeciesBase):
    ref: str = Field(
        min_length=1,
        description="Unique short label within species, such as s1. Plants reuse it as species_ref. Do not generate UUIDs; finalization derives IDs.",
    )


class Species(SpeciesBase, table=True):
    __tablename__ = "species"
    __table_args__ = (
        UniqueConstraint("name"),
        CheckConstraint("seed_light IN ('dim', 'bright')"),
        CheckConstraint("sprout_light IN ('dim', 'bright')"),
    )
    id: UUID = ColumnField(primary_key=True)


class PlantBase(GreenhouseModel):
    name: str = Field(min_length=1)


class PlantGeneration(PlantBase):
    species_ref: str = Field(
        min_length=1,
        description="Copy a ref from species exactly. Multiple plants can share a species. Do not use a UUID or invent a label.",
    )


class GreenhouseClock(GreenhouseModel, table=True):
    __tablename__ = "greenhouse_clock"
    __table_args__ = (CheckConstraint("id = 1"), CheckConstraint("tick >= 0"))
    id: int = ColumnField(default=1, primary_key=True)
    tick: int = 0


class Plant(PlantBase, table=True):
    __tablename__ = "plants"
    __table_args__ = (
        UniqueConstraint("name"),
        CheckConstraint("light IN ('off', 'dim', 'bright')"),
        CheckConstraint("stage IN ('stored', 'seed', 'sprout', 'bloom', 'dead')"),
        CheckConstraint("stage != 'stored' OR damage = 0"),
        CheckConstraint("damage BETWEEN 0 AND 2"),
        CheckConstraint("(stage = 'dead') = (damage = 2)"),
    )
    id: UUID = ColumnField(primary_key=True)
    species_id: UUID = ColumnField(foreign_key="species.id")
    light: Literal["off", "dim", "bright"] = ColumnField(default="off", sa_type=String)
    stage: Stage = ColumnField(default="stored", sa_type=String)
    damage: int = 0


class Observation(GreenhouseModel, table=True):
    __tablename__ = "observations"
    __table_args__ = (
        CheckConstraint("tick > 0"),
        CheckConstraint("before_damage BETWEEN 0 AND 2"),
        CheckConstraint("after_damage BETWEEN before_damage AND 2"),
        CheckConstraint("light IN ('dim', 'bright')"),
        CheckConstraint("before_stage IN ('seed', 'sprout', 'bloom', 'dead')"),
        CheckConstraint("after_stage IN ('seed', 'sprout', 'bloom', 'dead')"),
    )
    plant_id: UUID = ColumnField(foreign_key="plants.id", primary_key=True)
    tick: int = ColumnField(primary_key=True)
    light: Light = ColumnField(sa_type=String)
    before_stage: Stage = ColumnField(sa_type=String)
    after_stage: Stage = ColumnField(sa_type=String)
    before_damage: int
    after_damage: int


class GreenhouseGeneration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    species: list[SpeciesGeneration] = Field(min_length=2, max_length=2)
    plants: list[PlantGeneration] = Field(min_length=1)


class GreenhouseSeed(SqliteSeed):
    clock: list[GreenhouseClock] = Field(
        default_factory=lambda: [GreenhouseClock()], min_length=1, max_length=1
    )
    species: list[Species]
    plants: list[Plant]
    observations: list[Observation] = Field(default_factory=list)

    @classmethod
    def from_generated(cls, generated: GreenhouseGeneration) -> Self:
        species_by_ref = index_by_ref(
            (
                item.ref,
                Species(
                    id=uuid5(NAMESPACE_URL, f"alien-greenhouse/species/{item.name}"),
                    name=item.name,
                    seed_light=item.seed_light,
                    sprout_light=item.sprout_light,
                ),
            )
            for item in generated.species
        )
        species = resolve_refs(
            (plant.species_ref for plant in generated.plants), species_by_ref
        )
        return cls(
            species=list(species_by_ref.values()),
            plants=[
                Plant(
                    id=uuid5(NAMESPACE_URL, f"alien-greenhouse/plant/{plant.name}"),
                    name=plant.name,
                    species_id=kind.id,
                )
                for plant, kind in zip(generated.plants, species)
            ],
        )


class GreenhouseStore(SqliteStateStore[GreenhouseSeed]):
    verifier_views = (
        SqliteView(
            name="blooming_plants",
            description="Current blooming plants with species names and damage. Includes damaged blooms; not growth history or task success.",
            query="""
                SELECT p.id AS plant_id, p.name, s.name AS species_name, p.damage
                FROM plants AS p JOIN species AS s ON s.id = p.species_id
                WHERE p.stage = 'bloom'
            """,
        ),
    )

    def list_plants(self) -> dict:
        with self.session() as session:
            return {
                "tick": session.get(GreenhouseClock, 1).tick,
                "plants": [
                    {**plant.model_dump(mode="json"), "species_name": name}
                    for plant, name in session.exec(
                        select(Plant, Species.name)
                        .join(Species, Plant.species_id == Species.id)
                        .order_by(Plant.name)
                    )
                ],
            }

    def plant_seed(self, plant_id: UUID) -> dict:
        with self.transaction() as session:
            plant = session.get(Plant, plant_id)
            if plant is None:
                raise ValueError("unknown plant")
            if plant.stage != "stored":
                raise ValueError("only stored seeds can be planted")
            plant.stage = "seed"
            return plant.model_dump(mode="json")

    def set_light(self, plant_id: UUID, light: Light) -> dict:
        if light not in ("dim", "bright"):
            raise ValueError("light must be dim or bright")
        with self.transaction() as session:
            plant = session.get(Plant, plant_id)
            if plant is None:
                raise ValueError("unknown plant")
            plant.light = light
            return plant.model_dump(mode="json")

    def advance_time(self) -> dict:
        with self.transaction() as session:
            growing = session.exec(
                select(Plant, Species)
                .join(Species, Plant.species_id == Species.id)
                .where(Plant.stage.in_(("seed", "sprout")))
                .order_by(Plant.name)
            ).all()
            # Validate every chamber before advancing the shared clock or treating any plant.
            unlit = [plant.name for plant, _ in growing if plant.light == "off"]
            if unlit:
                raise ValueError(
                    "Set light to dim or bright before advancing time. "
                    f"Plants with lights off: {', '.join(unlit)}"
                )
            clock = session.get(GreenhouseClock, 1)
            clock.tick += 1
            observations = []
            for plant, species in growing:
                before = plant.stage
                before_damage = plant.damage
                required = (
                    species.seed_light if before == "seed" else species.sprout_light
                )
                if plant.light == required:
                    plant.stage = "sprout" if before == "seed" else "bloom"
                else:
                    plant.damage += 1
                    if plant.damage == 2:
                        plant.stage = "dead"
                observation = Observation(
                    plant_id=plant.id,
                    tick=clock.tick,
                    light=plant.light,
                    before_stage=before,
                    after_stage=plant.stage,
                    before_damage=before_damage,
                    after_damage=plant.damage,
                )
                # Inventory shows the next setting, so it cannot reveal the last treatment.
                plant.light = "off"
                session.add(observation)
                observations.append(observation.model_dump(mode="json"))
            return {"tick": clock.tick, "observations": observations}

    def read_observations(self, plant_id: UUID) -> list[dict]:
        """Read private treatment records for authoring and verification."""
        with self.session() as session:
            if session.get(Plant, plant_id) is None:
                raise ValueError("unknown plant")
            return [
                item.model_dump(mode="json")
                for item in session.exec(
                    select(Observation)
                    .where(Observation.plant_id == plant_id)
                    .order_by(Observation.tick)
                )
            ]


class GreenhouseServer(StatefulMcpServer[GreenhouseStore]):
    name = "greenhouse"

    def register_tools(self, app: FastMCP) -> None:
        app.add_tool(self.list_plants)
        app.add_tool(self.plant_seed)
        app.add_tool(self.set_light)
        app.add_tool(self.advance_time)

    def list_plants(self) -> dict:
        """Return the number of days elapsed (tick) and plants with IDs, names, species, light, stage, and cumulative damage."""
        return self.store.list_plants()

    def plant_seed(self, plant_id: UUID) -> dict:
        """Plant a stored seed without advancing time. It will receive today's treatment when you advance to the next day."""
        return self.store.plant_seed(plant_id)

    def set_light(self, plant_id: UUID, light: Light) -> dict:
        """Set one plant's chamber light to dim or bright without advancing time. All lights start off. The lights in treated chambers switch off overnight, so set the light for each growing plant every morning."""
        return self.store.set_light(plant_id, light)

    def advance_time(self) -> dict:
        """Advance the greenhouse to the next day and treat every seed and sprout with its current light. If any growing plant's light is off, the call lists those plants and nothing changes. Each species needs either dim or bright light at each growth stage. The right light advances growth. The wrong light adds one permanent damage point, and a second point kills the plant. The lights in treated chambers switch off overnight. Stored seeds, blooms, and dead plants are unchanged. Return the number of days elapsed (tick) and today's treatment observations."""
        return self.store.advance_time()


if __name__ == "__main__":
    GreenhouseServer.main()
