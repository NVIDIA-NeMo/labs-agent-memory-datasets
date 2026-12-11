# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Learn vendor and receiving behavior while completing simulated deliveries."""

import data_designer.config as dd
from data_designer.config.utils.io_helpers import serialize_data

from nemo_memory_datasets.domains import DomainDefinition
from nemo_memory_datasets.tool_servers import McpServerDefinition, WheelBuild
from nemo_memory_datasets.domains.inbound_supply_coordination.tool_servers.server import (
    SupplyServer,
)
from nemo_memory_datasets.domains.inbound_supply_coordination.tool_servers.state import (
    CURRENCY,
    TRANSPORT_RATES,
    SupplyGeneration,
)

NAME = "inbound-supply-coordination"
_SIMULATION_CONTEXT = (
    "You are operating a simulated supply chain. "
    f"You have the following tools available: {', '.join(tool.name for tool in SupplyServer.list_tool_specs())}. "
    "Use get_current_date for the current simulated business date. "
    "advance_shipment can move the shared calendar forward by several days and returns the updated current_date. "
    "Other tools inspect or plan work without advancing the date. "
    "System time describes the execution environment."
)
_TRANSPORT_GUIDANCE = (
    f"Transport rates in {CURRENCY}: {serialize_data(TRANSPORT_RATES)}. "
    "Durations use calendar days. Freight charges once per shipment; parcels charge per unit shipped. Each failed attempt adds its mode's failure charge. "
    "Parcels arrive sooner and skip freight receiving, but their cost grows with quantity, so freight is cheaper for larger releases. A deadline or charge limit can make the mode choice matter."
)
_INSPECTION_LESSON_GUIDANCE = "Use at least two vendors with different inspection delays in this scenario. Earlier work must establish each vendor's behavior through collection feedback and component dates. Later work must require applying the correct vendor's lesson to new orders and dates, rather than one shared lag or a copied collection date. Include mixed stock/custom orders to test the stock boundary. Preserve shipment feedback. If memory saves retries or charges, make that objective explicit. Allow investigation through retained history; do not impose an unstated retry limit."
_ALLOCATION_LESSON_GUIDANCE = "Establish one plausible customer allocation rule with a business reason and a condition or exception during useful work. Provide several feasible release quantities, with the earlier rule selecting among them. Change component ratios and quantities so copying a previous shipment does not recover the rule. Complete-kit arithmetic and a request that fixes every quantity do not test a retained allocation rule."
OPERATIONS = {
    "dispatch_readiness": {
        "custom_inspection": f"Infer a vendor's inspection lag by combining actual collection feedback with component readiness records. Apply the inferred rule to new dates and mixed stock/custom orders. {_INSPECTION_LESSON_GUIDANCE}",
        "freight_bottleneck": f"Recover a time-sensitive custom order. Learn why express transit cannot remove an upstream inspection delay. Later choose a feasible collection and transport plan. {_INSPECTION_LESSON_GUIDANCE}",
    },
    "kit_allocation": {
        "complete_installations": f"Apply a private customer commissioning-batch rule while delivering useful kits. {_ALLOCATION_LESSON_GUIDANCE}",
        "scarce_component": f"Apply a customer's release-and-reserve arrangement while delivering useful kits. A commissioning replacement reserve or staged installation limit changes release quantities on later orders with different component ratios. {_ALLOCATION_LESSON_GUIDANCE} A reserve must reduce the feasible release; another component shortage must not make it automatic.",
    },
    "combined_recovery": {
        "installation_then_spares": f"Complete an installation delivery with complete-kit and freight-receiving requirements while learning inspection readiness. Transfer the inspection lesson to a new rollout, then handle stocked parcel spares. {_INSPECTION_LESSON_GUIDANCE}",
    },
}

inbound_supply_coordination_domain = DomainDefinition(
    name=NAME,
    input_columns=(
        dd.SamplerColumnConfig(
            name="initial_business_date",
            sampler_type=dd.SamplerType.DATETIME,
            params=dd.DatetimeSamplerParams(
                start="2024-01-01",
                end="2026-06-30",
                unit="D",
            ),
            convert_to="%Y-%m-%d",
        ),
        dd.SamplerColumnConfig(
            name="operation_family",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=list(OPERATIONS)),
            conditional_params={
                "memory_dependency_source == 'user_provided_fact'": dd.CategorySamplerParams(
                    values=["kit_allocation"]
                ),
                "memory_dependency_source != 'user_provided_fact'": dd.CategorySamplerParams(
                    values=["dispatch_readiness", "combined_recovery"]
                ),
            },
        ),
        dd.SamplerColumnConfig(
            name="operation_variant",
            sampler_type=dd.SamplerType.SUBCATEGORY,
            params=dd.SubcategorySamplerParams(
                category="operation_family",
                values={k: list(v) for k, v in OPERATIONS.items()},
            ),
        ),
        dd.ExpressionColumnConfig(
            name="operation_guidance",
            expr="{{ "
            + serialize_data(OPERATIONS)
            + "[operation_family][operation_variant] }}",
        ),
    ),
    scenario_prompt="""\
## Domain: Inbound Supply Coordination

Create a fictional {{ operation_family }} / {{ operation_variant }} scenario. {{ operation_guidance }} Describe the business goal, progression, and knowledge to retain. Leave exact customer rules, quantities, and other dates to the blueprint.

The initial business date is {{ initial_business_date }}. Preserve this exact date in the scenario brief. Derive later business dates from this date.

Coordinate purchase orders, component releases, collections, and receipts. Earlier work establishes knowledge that later sessions apply to new orders under changed conditions.

Reported component readiness, collection readiness, and complete-kit availability are different. Each order has a fixed vendor, destination, and component stock. Tools reserve components, arrange receiving, and execute shipment attempts. They retain failures and charges; they cannot change production or simulate correspondence.
""",
    environment_rules=f"""\
Orders have fixed vendors, destinations, and reported component quantities. Tools reserve components within each order; they cannot transfer stock, change suppliers, or advance production. Carriers accept loose components. Customer allocation, complete-kit, reserve, and partial-delivery rules are not enforced or revealed by shipment tools.

A custom line becomes collectible on vendor_ready_on plus its vendor's custom_inspection_days. Stock lines become collectible on vendor_ready_on with no inspection delay. A shipment waits for its latest eligible component. Failed collection feedback reports that shipment's earliest collection date, not a vendor-wide formula. Vendor inspection settings are absent from public lookups.

Only advance_shipment advances the shared calendar. A collection attempt runs on max(current_date, collection_on). A delivery attempt runs on max(current_date, arrival_on). A successful attempt sets current_date to the attempt day. A failed attempt sets it to the attempt day plus one calendar day. The calendar never moves backward. Attempts on different orders share the same calendar. Each session continues from the state left by earlier sessions. Planning, amendment, cancellation, booking, and lookups do not advance time.

Collection sets arrival_on to the actual collection day plus the selected service's transit_days. Freight requires the site's freight entrance and, when required, an appointment for the actual delivery attempt day at that site. Parcels use purchasing reception and do not require freight appointments. Failed deliveries set arrival_on to the next calendar day. Successful deliveries record received_on as the actual attempt day. Site receiving details are public through get_site.

{_TRANSPORT_GUIDANCE}

Successful collection incurs the selected transport charge. Successful delivery has no additional charge. Each failed attempt incurs the listed failure charge for its mode. Planning, amendment, cancellation, and booking have no charge. Calls on received or cancelled shipments leave the calendar and charges unchanged. order_budgets records cumulative spend and optional limits, but tools do not block physically valid actions when spending exceeds a limit. Prices and individual event charges are public; aggregate accounting and limits are private.

Plans, estimated arrivals, and appointments do not establish collection or receipt. Collected shipments can be amended but cannot be cancelled. Collection schedules can change only before collection. Shipment history retains plans, amendments, cancellations, attempts, charges, and receipts. Order events by shipment_events.id, including events on the same day.
""",
    environment_dynamics_hint="""\
Private vendor inspection settings in the current generated environment:
{% for vendor in tool_state["inbound-supply"]["vendors"] %}
{{ vendor.name }}: custom_inspection_days = {{ vendor.custom_inspection_days }} calendar days.
{% endfor %}
Use these settings to construct feasible reference actions and checks. The evaluated agent must infer vendor behavior from collection feedback and component readiness records.
""",
    task_generation_hint=f"""\
Begin each user request with this simulation setup:

{_SIMULATION_CONTEXT}

Then state the business request. Name target orders by purchase-order reference. Specify whether the business needs dispatch or receipt, with the applicable quantities, deadline, and charge limit. Let the agent choose tools and recovery steps. Initial learning work must allow recovery; do not require a failed attempt or an unfinished delivery solely to create later work.

Derive business dates from the scenario's initial business date. When a request specifies a date, use an absolute ISO date. Leave collection scheduling to the agent unless the business requirement fixes it. Choose deadlines that allow for inspection, transit, recovery, and earlier work. Use the persisted calendar for the current business date in later sessions because earlier shipment attempts can advance it.

Earlier sessions create any pending delivery or history needed later. Keep the entire sequence feasible, including inspection, transit, recovery, and earlier work. A dispatch needs a feasible receiving plan; do not leave a known invalid appointment for a later recovery task.

When inspection behavior is the retained lesson, reuse at least two vendor identities across learning and application sessions. Leave enough time to learn and apply each vendor's behavior. Preserve the agent's need to discover hidden conditions and exceptions through earlier work.

Customer allocations select quantities within an order. Complete-kit acceptance, reserves, commissioning batches, and partial-delivery rules come from user instructions. State mandatory routing choices explicitly; permission to use a mode does not prohibit alternatives. A lookup of public receiving details does not test a retained lesson.
""",
    verifier_generation_hint="""\
Dispatch requires a collected event; receipt requires received status and received_on within the deadline. Plans, arrival estimates, and receiving appointments do not prove delivery. Count quantities only in the requested lifecycle phase. Cancelled shipments release reservations and do not count as dispatched goods.

Compute complete kits by summing eligible quantities per SKU, dividing by kit_parts requirements, and taking the minimum. Compare against the authorized release. Received shipments have already passed the receiving entrance and appointment checks.

Use shipment_events.id to order attempts within a day. collection_on is a planned date; arrival_on is an estimate. Collected events and received_on establish actual execution. Preserve earlier receipts and distinguish new work with the before snapshot.

Only collected, collection_failed, and delivery_failed events incur charges. Charges depend on mode, service, and parcel units; use shipment_events.charge for actual amounts. order_budgets joins purchase_orders on order_id and records cumulative spent_amount and optional limit_amount. A null limit means no cap. Tools record overspending without blocking shipments. Check each stated charge cap. Whole-order caps are invariants; use new shipment events for step-specific charges. Grade limits only when the user establishes them. A cap equal to the express price does not require express service when standard meets the deadline.

Grade shipment decisions and consequences against the explicit objective, separately from routine receipt. When the objective requires a successful first attempt, require an actual attempt and evaluate the first relevant new event. Later correction cannot satisfy that objective. Keep collection failures separate from receiving failures. Do not grade the presence of private vendor configuration.
""",
    mcp_servers=(
        McpServerDefinition(
            server=SupplyServer,
            generation_model=SupplyGeneration,
            runtime=WheelBuild(distribution="nemo-memory-datasets"),
            seed_finalizer_columns=("initial_business_date",),
            state_generation_hint="""\
Seed vendors, sites, kit bills of materials, and unfulfilled purchase orders with the blueprint's references. Include all orders needed by the sequence. Provide enough components for the authorized releases. Leave shipments, appointments, and events empty; earlier sessions create the history needed later.

Set today to {{ initial_business_date }}. Preserve the task's dates and deadlines. Choose readiness dates that account for vendor inspection delays, transport times, and the shared calendar. Earlier work must leave enough time for later orders without moving the calendar backward.

Vendor custom_inspection_days is private runtime configuration; keep it out of public names and descriptions. Site receiving details are public. Set transport_budget only for an explicit cumulative order charge limit; otherwise use null. Finalization creates private budget rows with zero spend.

Choose vendor-specific inspection delays that preserve the blueprint's observed outcomes and feasible schedules. Give vendors with custom goods in this scenario distinct delays within 0-14 calendar days when the blueprint leaves those values open.
""",
        ),
    ),
)
