# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise scoped lessons through completed deliveries and retained failures."""

import asyncio
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from datetime import date
from uuid import UUID

import pytest
from jinja2 import Environment, StrictUndefined
from sqlalchemy.exc import IntegrityError

from nemo_memory_datasets.tool_servers.sql import evaluate_query

from nemo_memory_datasets.domains.inbound_supply_coordination.domain import (
    inbound_supply_coordination_domain,
)
from nemo_memory_datasets.domains.inbound_supply_coordination.tool_servers.server import (
    SupplyServer,
)
from nemo_memory_datasets.domains.inbound_supply_coordination.tool_servers.state import (
    CURRENCY,
    TRANSPORT_RATES,
    SupplyGeneration,
    SupplySeed,
    SupplyStore,
)


@pytest.fixture
def supply():
    return {
        "today": "2026-11-01",
        "vendors": [
            {
                "ref": "vendor",
                "name": "Alder Manufacturing",
                "custom_inspection_days": 2,
            }
        ],
        "sites": [
            {
                "ref": "site",
                "name": "North Campus",
                "address": "18 Market Road",
                "purchasing_entrance": "Reception",
                "freight_entrance": "Dock C",
            }
        ],
        "kits": [
            {
                "ref": "kit_a",
                "name": "Install kit",
                "components": {"FRAME": 2, "HUB": 1},
            }
        ],
        "orders": [
            {
                "reference": reference,
                "purpose": purpose,
                "due_on": due,
                "kit_ref": "kit_a" if mode == "custom" else None,
                "vendor_ref": "vendor",
                "site_ref": "site",
                "lines": [
                    {
                        "sku": "FRAME",
                        "ordered_units": 10,
                        "reported_ready_units": 10,
                        "vendor_ready_on": ready,
                        "supply_mode": mode,
                    },
                    {
                        "sku": "HUB",
                        "ordered_units": 10,
                        "reported_ready_units": 4,
                        "vendor_ready_on": ready,
                        "supply_mode": mode,
                    },
                ],
            }
            for reference, purpose, ready, due, mode in [
                ("PO-101", "Installation", "2026-11-01", "2026-11-06", "custom"),
                ("PO-102", "Installation", "2026-11-10", "2026-11-13", "custom"),
                ("PO-103", "Spare parts", "2026-11-20", "2026-11-21", "stock"),
            ]
        ],
    }


def start(tmp_path, supply):
    path = tmp_path / "supply.sqlite"
    seed = SupplySeed.from_generated(SupplyGeneration.model_validate(supply))
    SupplyStore.materialize(path, seed)
    return path, SupplyStore.load(path)


def test_supply_tools_expose_delivery_details_and_hide_private_state(tmp_path, supply):
    supply["orders"][0]["transport_budget"] = 155
    _, store = start(tmp_path, supply)
    server = SupplyServer(store)
    specs = SupplyServer.list_tool_specs()
    assert all(spec.outputSchema is not None for spec in specs)

    async def exercise():
        async def call(name, **arguments):
            _, result = await server.app.call_tool(name, arguments)
            return result

        assert await call("get_current_date") == {"current_date": "2026-11-01"}
        orders = (await call("list_orders"))["result"]
        order = await call("get_order", order_id=orders[0]["id"])
        site = await call("get_site", site_id=order["site_id"])
        services = {
            (item["mode"], item["service"]): item
            for item in (await call("list_transport_services"))["result"]
        }
        assert order["vendor_name"] == "Alder Manufacturing"
        assert order["current_date"] == "2026-11-01"
        assert order["kit_id"] == "Install kit"
        assert order["kit_components"] == {"FRAME": 2, "HUB": 1}
        assert site["freight_entrance"] == "Dock C"
        assert site["freight_appointment_required"] is True
        assert services["freight", "standard"]["transit_days"] == 3
        assert services["freight", "standard"]["charge"] == 450
        assert (
            services["freight", "standard"]["failure_charges"]["collection_failed"]
            == 250
        )
        assert (
            services["freight", "express"]["failure_charges"]["delivery_failed"] == 400
        )
        assert services["parcel", "express"]["transit_days"] == 1
        assert services["parcel", "express"]["pricing"] == "per_unit"
        assert {item["currency"] for item in services.values()} == {"USD"}

        planned = await call(
            "plan_shipment",
            order_id=order["id"],
            quantities={"FRAME": 1},
            collection_on="2026-11-01",
            mode="freight",
            service="standard",
            entrance="Reception",
        )
        failed = await call("advance_shipment", shipment_id=planned["id"])
        assert failed["status"] == "collection_failed"
        assert failed["current_date"] == "2026-11-02"
        slot = await call("book_receiving_slot", site_id=site["id"], on="2026-11-06")
        assert slot["freight_entrance"] == "Dock C"
        await call(
            "amend_shipment",
            shipment_id=planned["id"],
            collection_on="2026-11-03",
            entrance=slot["freight_entrance"],
            appointment_id=slot["id"],
        )
        collected = await call("advance_shipment", shipment_id=planned["id"])
        assert collected["status"] == "in_transit"
        assert collected["current_date"] == "2026-11-03"
        received = await call("advance_shipment", shipment_id=planned["id"])
        assert received["status"] == "received"
        assert received["current_date"] == "2026-11-06"
        repeated = await call("advance_shipment", shipment_id=planned["id"])
        assert repeated["current_date"] == received["current_date"]
        assert repeated["event"] is None
        history = (await call("list_shipment_events", order_id=order["id"]))["result"]
        assert [event["code"] for event in history] == [
            "planned",
            "collection_failed",
            "amended",
            "collected",
            "received",
        ]

        other = await call(
            "plan_shipment",
            order_id=order["id"],
            quantities={"HUB": 1},
            collection_on="2026-11-06",
            mode="parcel",
            service="standard",
            entrance="Reception",
        )
        cancelled = await call("cancel_shipment", shipment_id=other["id"])
        assert cancelled["status"] == "cancelled"
        closed = await call("advance_shipment", shipment_id=other["id"])
        assert closed["current_date"] == "2026-11-06"
        assert await call("get_current_date") == {"current_date": "2026-11-06"}
        public = json.dumps(
            [orders, order, site, list(services.values()), history, received, closed]
        )
        for private_field in (
            "custom_inspection_days",
            "transport_budget",
            "limit_amount",
            "spent_amount",
        ):
            assert private_field not in public

    asyncio.run(exercise())


@pytest.mark.parametrize("delays", [(1, 4), (3, 9), (7, 14)])
def test_collection_uses_each_vendors_inspection_delay(tmp_path, supply, delays):
    supply["vendors"][0]["custom_inspection_days"] = delays[0]
    supply["vendors"].append(
        {
            "ref": "other_vendor",
            "name": "Birch Manufacturing",
            "custom_inspection_days": delays[1],
        }
    )
    supply["orders"][1]["vendor_ref"] = "other_vendor"
    _, store = start(tmp_path, supply)
    server = SupplyServer(store)
    orders = {order.reference: order for order in server.list_orders()}
    for reference, ready, delay in [
        ("PO-101", 1, delays[0]),
        ("PO-102", 10, delays[1]),
    ]:
        planned = server.plan_shipment(
            orders[reference].id,
            {"FRAME": 1},
            date(2026, 11, ready),
            "parcel",
            "standard",
            "Reception",
        )
        failed = server.advance_shipment(planned.id)
        assert failed.status == "collection_failed"
        assert (
            json.loads(failed.event.details_json)["earliest_collection_on"]
            == date(2026, 11, ready + delay).isoformat()
        )


def test_current_date_tracks_shared_calendar(tmp_path, supply):
    path, store = start(tmp_path, supply)
    initial = {"current_date": "2026-11-01"}
    assert store.get_current_date() == initial
    order = next(o for o in store.list_orders() if o["reference"] == "PO-103")
    shipment = store.plan_shipment(
        UUID(order["id"]),
        {"FRAME": 1},
        date(2026, 11, 20),
        "parcel",
        "express",
        "Reception",
    )
    assert store.get_current_date() == initial
    store.advance_shipment(shipment["id"])
    assert store.get_current_date() == {"current_date": "2026-11-20"}
    store.advance_shipment(shipment["id"])
    expected = {"current_date": "2026-11-21"}
    assert store.get_current_date() == expected
    assert SupplyStore.load(path).get_current_date() == expected


@pytest.mark.parametrize("budget_limit", [None, 1700, 1750])
def test_recovery_transfer_and_stocked_parcel_boundary(tmp_path, supply, budget_limit):
    supply["orders"][0]["transport_budget"] = budget_limit
    path, store = start(tmp_path, supply)
    orders = {o["reference"]: UUID(o["id"]) for o in store.list_orders()}
    site = UUID(store.list_orders()[0]["site_id"])
    first = store.plan_shipment(
        orders["PO-101"],
        {"FRAME": 8, "HUB": 4},
        date(2026, 11, 1),
        "freight",
        "express",
        "Reception",
    )
    failure = store.advance_shipment(first["id"])
    assert failure["status"] == "collection_failed"
    assert failure["current_date"] == "2026-11-02"
    assert store.get_current_date() == {"current_date": "2026-11-02"}
    assert "2026-11-03" in failure["event"]["details_json"]
    assert "inspection" in failure["event"]["details_json"]
    amended = store.amend_shipment(first["id"], collection_on=date(2026, 11, 3))
    assert json.loads(amended["event"]["details_json"]) == {
        "collection_on": "2026-11-03"
    }
    assert store.advance_shipment(first["id"])["status"] == "in_transit"
    assert store.get_order(orders["PO-101"])["complete_kits_received"] == 0
    failure = store.advance_shipment(first["id"])
    assert failure["status"] == "delivery_failed"
    assert failure["current_date"] == "2026-11-06"
    assert store.get_current_date() == {"current_date": "2026-11-06"}
    slot = store.book_receiving_slot(site, date(2026, 11, 6))
    store.amend_shipment(
        first["id"], entrance=slot["freight_entrance"], appointment_id=slot["id"]
    )
    assert store.advance_shipment(first["id"])["status"] == "received"
    assert store.get_order(orders["PO-101"])["complete_kits_received"] == 4
    assert (
        sum(e["charge"] for e in store.list_shipment_events(orders["PO-101"]))
        == 250 + 1100 + 400
    )

    # A fresh store reuses the inspection lesson; express freight would arrive
    # after the 2026-11-13 deadline, so parcels fast-track the release per unit.
    store = SupplyStore.load(path)
    second = store.plan_shipment(
        orders["PO-102"],
        {"FRAME": 8, "HUB": 4},
        date(2026, 11, 12),
        "parcel",
        "express",
        "Reception",
    )
    assert store.advance_shipment(second["id"])["event"]["charge"] == 12 * 40
    assert store.advance_shipment(second["id"])["received_on"] == "2026-11-13"
    assert [e["code"] for e in store.list_shipment_events(orders["PO-102"])] == [
        "planned",
        "collected",
        "received",
    ]

    # Stocked parcels can ship loose components immediately to purchasing.
    store = SupplyStore.load(path)
    third = store.plan_shipment(
        orders["PO-103"],
        {"FRAME": 1},
        date(2026, 11, 20),
        "parcel",
        "express",
        "Reception",
    )
    assert store.advance_shipment(third["id"])["status"] == "in_transit"
    assert store.advance_shipment(third["id"])["received_on"] == "2026-11-21"
    before = store.list_shipment_events(orders["PO-103"])
    store.advance_shipment(third["id"])
    assert store.list_shipment_events(orders["PO-103"]) == before
    assert store.get_order(orders["PO-101"])["complete_kits_received"] == 4
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(
            "SELECT p.reference, b.limit_amount, b.spent_amount "
            "FROM order_budgets b JOIN purchase_orders p ON p.id=b.order_id "
            "ORDER BY p.reference"
        ).fetchall()
    assert rows == [
        ("PO-101", budget_limit, 1750),
        ("PO-102", None, 480),
        ("PO-103", None, 40),
    ]
    within_budget = evaluate_query(
        path,
        "SELECT b.limit_amount IS NULL OR b.spent_amount <= b.limit_amount "
        "FROM order_budgets b JOIN purchase_orders p ON p.id=b.order_id "
        "WHERE p.reference='PO-101'",
    )
    assert within_budget == (budget_limit is None or budget_limit >= 1750)


def test_reservation_audit_distinguishes_planning_from_later_collection(
    tmp_path, supply
):
    supply["vendors"][0]["custom_inspection_days"] = 0
    _, store = start(tmp_path, supply)
    order = UUID(store.list_orders()[0]["id"])
    first = store.plan_shipment(
        order, {"FRAME": 1}, date(2026, 11, 1), "parcel", "express", "Reception"
    )
    store.advance_shipment(first["id"])
    second = store.plan_shipment(
        order, {"FRAME": 1}, date(2026, 11, 1), "parcel", "express", "Reception"
    )
    store.advance_shipment(first["id"])
    store.advance_shipment(second["id"])
    events = store.list_shipment_events(order)
    receipt = next(
        e for e in events if e["shipment_id"] == first["id"] and e["code"] == "received"
    )
    collection = next(
        e
        for e in events
        if e["shipment_id"] == second["id"] and e["code"] == "collected"
    )
    planning = next(
        e for e in events if e["shipment_id"] == second["id"] and e["code"] == "planned"
    )
    assert receipt["id"] < collection["id"]
    assert planning["id"] < receipt["id"]
    assert planning["details"]["quantities"] == {"FRAME": 1}


def test_shipment_history_preserves_original_plan_after_amendment(tmp_path, supply):
    path, store = start(tmp_path, supply)
    order = store.list_orders()[0]
    order_id, site_id = UUID(order["id"]), UUID(order["site_id"])
    original_slot = store.book_receiving_slot(site_id, date(2026, 11, 4))
    corrected_slot = store.book_receiving_slot(site_id, date(2026, 11, 6))
    shipment = store.plan_shipment(
        order_id,
        {"FRAME": 2, "HUB": 1},
        date(2026, 11, 1),
        "freight",
        "standard",
        "Reception",
        original_slot["id"],
    )
    store.amend_shipment(
        shipment["id"],
        collection_on=date(2026, 11, 3),
        entrance="Dock C",
        appointment_id=corrected_slot["id"],
    )

    reloaded = SupplyStore.load(path)
    events = reloaded.list_shipment_events(order_id)
    assert [event["code"] for event in events] == ["planned", "amended"]
    assert events[0]["details"] == {
        "quantities": {"FRAME": 2, "HUB": 1},
        "collection_on": "2026-11-01",
        "entrance": "Reception",
        "appointment_id": original_slot["id"],
    }
    assert events[1]["details"] == {
        "collection_on": "2026-11-03",
        "entrance": "Dock C",
        "appointment_id": corrected_slot["id"],
    }
    current = reloaded.get_order(order_id)["shipments"][0]
    assert all(current[key] == value for key, value in events[1]["details"].items())


def test_reservation_limits_and_cancellation_preserve_costs(tmp_path, supply):
    path, store = start(tmp_path, supply)
    order = UUID(store.list_orders()[0]["id"])
    first = store.plan_shipment(
        order, {"FRAME": 10}, date(2026, 11, 1), "freight", "standard", "Reception"
    )
    with pytest.raises(ValueError, match="unallocated"):
        store.plan_shipment(
            order,
            {"HUB": 1, "FRAME": 1},
            date(2026, 11, 1),
            "parcel",
            "express",
            "Reception",
        )
    assert len(store.get_order(order)["shipments"]) == 1
    store.advance_shipment(first["id"])
    store.cancel_shipment(first["id"])
    store.cancel_shipment(first["id"])
    events = store.list_shipment_events(order)
    assert [e["code"] for e in events] == ["planned", "collection_failed", "cancelled"]
    assert sum(e["charge"] for e in events) == 250
    assert evaluate_query(path, "SELECT SUM(spent_amount)=250 FROM order_budgets")
    assert store.get_order(order)["lines"][0]["unallocated_units"] == 10
    with pytest.raises(ValueError, match="past"):
        store.plan_shipment(
            order, {"FRAME": 1}, date(2026, 11, 1), "parcel", "express", "Reception"
        )
    with pytest.raises(ValueError, match="past"):
        store.book_receiving_slot(
            UUID(store.list_orders()[0]["site_id"]), date(2026, 11, 1)
        )


def test_partial_components_do_not_count_as_complete_kits(tmp_path, supply):
    supply["vendors"][0]["custom_inspection_days"] = 0
    _, store = start(tmp_path, supply)
    order = UUID(store.list_orders()[0]["id"])
    shipment = store.plan_shipment(
        order,
        {"FRAME": 8, "HUB": 1},
        date(2026, 11, 1),
        "parcel",
        "express",
        "Reception",
    )
    store.advance_shipment(shipment["id"])
    store.advance_shipment(shipment["id"])
    assert store.get_order(order)["complete_kits_received"] == 1
    with pytest.raises(ValueError, match="closed"):
        store.amend_shipment(shipment["id"], entrance="Dock C")
    with pytest.raises(ValueError, match="collected"):
        store.cancel_shipment(shipment["id"])


def test_appointment_belongs_to_site_and_actual_delivery_day(tmp_path, supply):
    supply["vendors"][0]["custom_inspection_days"] = 0
    _, store = start(tmp_path, supply)
    order = UUID(store.list_orders()[0]["id"])
    site = UUID(store.list_orders()[0]["site_id"])
    slot = store.book_receiving_slot(site, date(2026, 11, 4))
    shipment = store.plan_shipment(
        order,
        {"HUB": 1},
        date(2026, 11, 1),
        "freight",
        "express",
        slot["freight_entrance"],
        slot["id"],
    )
    store.advance_shipment(shipment["id"])
    assert store.advance_shipment(shipment["id"])["status"] == "delivery_failed"
    with pytest.raises(ValueError, match="already occurred"):
        store.amend_shipment(shipment["id"], collection_on=date(2026, 11, 3))
    assert store.advance_shipment(shipment["id"])["status"] == "received"


def test_collection_failure_names_pending_production_and_rejects_unknown_slot(
    tmp_path, supply
):
    _, store = start(tmp_path, supply)
    orders = {o["reference"]: UUID(o["id"]) for o in store.list_orders()}
    with pytest.raises(ValueError, match="Unknown appointments"):
        store.plan_shipment(
            orders["PO-103"],
            {"FRAME": 1},
            date(2026, 11, 1),
            "freight",
            "standard",
            "Dock C",
            999,
        )
    # Stocked goods have no inspection, so the reason must not blame it.
    shipment = store.plan_shipment(
        orders["PO-103"],
        {"FRAME": 1},
        date(2026, 11, 1),
        "parcel",
        "standard",
        "Reception",
    )
    details = json.loads(
        store.advance_shipment(shipment["id"])["event"]["details_json"]
    )
    assert details["earliest_collection_on"] == "2026-11-20"
    assert "not yet reported ready" in details["reason"]
    assert "inspection" not in details["reason"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s["kits"].append(dict(s["kits"][0])), "duplicate ref: 'kit_a'"),
        (
            lambda s: s["kits"].append(dict(s["kits"][0], ref="kit_b")),
            "UNIQUE constraint failed: kits.id",
        ),
        (
            lambda s: s["orders"][0].update(kit_ref="Install kit"),
            "unknown ref: 'Install kit'",
        ),
        (lambda s: s["orders"][0]["lines"].pop(), "lacks kit components"),
    ],
)
def test_seed_rejects_inconsistent_kits(supply, change, message):
    change(supply)
    with pytest.raises(ValueError, match=message):
        SupplyStore.validate_seed(
            SupplySeed.from_generated(SupplyGeneration.model_validate(supply))
        )


def test_supply_seed_preserves_order_ids_and_validates_links_and_quantities(supply):
    seed = SupplySeed.from_generated(SupplyGeneration.model_validate(supply))
    SupplyStore.validate_seed(seed)
    changed = deepcopy(supply)
    changed["vendors"][0]["ref"] = "renamed"
    changed["kits"][0]["ref"] = "install"
    changed["orders"].reverse()
    for order in changed["orders"]:
        order["vendor_ref"] = "renamed"
        if order["kit_ref"] is not None:
            order["kit_ref"] = "install"
    second = SupplySeed.from_generated(SupplyGeneration.model_validate(changed))
    assert {o.reference: (o.id, o.kit_id) for o in seed.purchase_orders} == {
        o.reference: (o.id, o.kit_id) for o in second.purchase_orders
    }
    changed["orders"][0]["vendor_ref"] = "missing"
    with pytest.raises(ValueError, match="unknown ref: 'missing'"):
        SupplySeed.from_generated(SupplyGeneration.model_validate(changed))
    supply["orders"][0]["lines"][0]["reported_ready_units"] = 11
    with pytest.raises(ValueError, match="CHECK"):
        SupplyStore.validate_seed(
            SupplySeed.from_generated(SupplyGeneration.model_validate(supply))
        )


def test_accounting_rolls_back_with_failed_event_write(tmp_path, supply):
    path, store = start(tmp_path, supply)
    order = UUID(store.list_orders()[0]["id"])
    shipment = store.plan_shipment(
        order, {"FRAME": 1}, date(2026, 11, 3), "parcel", "standard", "Reception"
    )
    with store.transaction() as session:
        session.connection().exec_driver_sql(
            "CREATE TRIGGER reject_charge BEFORE INSERT ON shipment_events "
            "WHEN NEW.code='collected' BEGIN SELECT RAISE(ABORT, 'charge rejected'); END"
        )
    with pytest.raises(IntegrityError, match="charge rejected"):
        store.advance_shipment(shipment["id"])
    reloaded = SupplyStore.load(path)
    assert reloaded.get_order(order)["shipments"][0]["status"] == "planned"
    assert reloaded.get_order(order)["current_date"] == "2026-11-01"
    assert evaluate_query(path, "SELECT SUM(spent_amount)=0 FROM order_budgets")
    assert [event["code"] for event in reloaded.list_shipment_events(order)] == [
        "planned"
    ]


def test_supply_prompts_preserve_initial_date_and_seed_schema():
    domain = inbound_supply_coordination_domain
    initial_business_date = "2025-12-05"
    renderer = Environment(undefined=StrictUndefined)
    rendered = renderer.from_string(domain.scenario_prompt).render(
        operation_family="combined_recovery",
        operation_variant="installation_then_spares",
        operation_guidance="Complete deliveries.",
        initial_business_date=initial_business_date,
    )
    assert "installation_then_spares" in rendered
    assert f"The initial business date is {initial_business_date}." in rendered
    [server] = domain.mcp_servers
    state_guidance = renderer.from_string(server.state_generation_hint).render(
        initial_business_date=initial_business_date,
    )
    assert f"Set today to {initial_business_date}." in state_guidance
    schema = SupplyGeneration.model_json_schema()
    assert list(schema["properties"]) == ["today", "vendors", "sites", "kits", "orders"]
    assert "shipments" not in schema["properties"]


def test_supply_guidance_uses_runtime_transport_rates():
    renderer = Environment(undefined=StrictUndefined)
    rendered = renderer.from_string(
        inbound_supply_coordination_domain.environment_rules
    ).render()
    rates = json.loads(
        rendered.split(f"Transport rates in {CURRENCY}: ", 1)[1].split(
            ". Durations", 1
        )[0]
    )
    assert rates == TRANSPORT_RATES


@pytest.mark.parametrize("inspection_days", [0, 5, 14])
def test_environment_dynamics_use_current_vendor_settings(supply, inspection_days):
    domain = inbound_supply_coordination_domain
    supply["vendors"][0]["custom_inspection_days"] = inspection_days
    seed = SupplySeed.from_generated(SupplyGeneration.model_validate(supply))
    renderer = Environment(undefined=StrictUndefined)
    rendered = renderer.from_string(domain.environment_dynamics_hint).render(
        tool_state={"inbound-supply": seed.model_dump(mode="json")},
    )
    assert (
        f"Alder Manufacturing: custom_inspection_days = {inspection_days} calendar days."
        in rendered
    )
