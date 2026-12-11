# Inbound supply coordination

`inbound-supply-coordination` covers purchase orders, component allocation, shipment attempts, receiving appointments, and receipts. The sampler varies dispatch readiness, complete-kit allocation, and combined recovery. Each family has narrower workflow variants.

The domain provides eleven MCP tools with explicit response models. `list_orders` exposes order details, vendor and site identities, and the simulated business date. `get_order` adds component readiness, kit requirements, and shipment details. `get_site` exposes purchasing and freight entrances and appointment requirements. `list_transport_services` lists USD rates, transit times, and failure charges by mode and service. Freight charges per shipment. Parcels charge per unit shipped and arrive sooner.

Orders have fixed vendors, destinations, and reported component quantities. `plan_shipment` reserves components. `amend_shipment` updates an open shipment's receiving details or uncollected schedule. `cancel_shipment` releases an uncollected shipment's reservations. `book_receiving_slot` creates a receiving appointment. Freight uses the site's freight entrance and, when required, an appointment for the delivery day. Parcels use purchasing reception.

Custom goods become collectible after reported production readiness plus the vendor's inspection delay. Each vendor has a fixed delay from zero to fourteen calendar days. Stock goods have no inspection delay. Failed collections report the shipment's earliest collection date. Customer instructions define allocation, complete-kit, reserve, and partial-delivery requirements. Shipment tools accept loose components and do not enforce these customer rules.

`advance_shipment` executes one collection or delivery attempt and returns the updated `current_date`. Failed attempts consume one calendar day and incur a charge. `get_current_date` reads the same shared calendar without changing it. Other tools do not advance the calendar. System time describes the execution environment.

`list_shipment_events` returns retained plans, amendments, cancellations, attempts, charges, and receipts in event order. Planning events retain the original quantities, collection date, entrance, and appointment. Event IDs order actions within the same day. The agent can inspect this history across sessions.

Use `nemo-memory-datasets generate --domain inbound-supply-coordination` with your model configuration. For Harbor conversion or qualification, supply the `nemo-memory-datasets` wheel. The scenario sampler supplies the initial business date, and shipment attempts advance the persisted calendar.

The initial generation schema contains vendors, sites, kit components, and orders. Finalization derives stable IDs and leaves appointments, shipments, and events empty. State-changing tools commit their actions to SQLite.

### Private cost and budget accounting

Each order has an `order_budgets` row. `spent_amount` starts at zero and increases by actual transport and failed-attempt charges in the same transaction as the shipment event. Planning and booking have no charge. Cancellation preserves previous charges. Repeated calls on a completed shipment do not charge again.

`transport_budget` in generation input supplies an optional cumulative limit for that order. The tools continue to execute physically valid actions when spending exceeds a limit. The verifier grades the budget requirement. A null limit is unrestricted.

Budget limits and cumulative accounting fields are not returned by business tools. Prices and individual event charges remain visible. SQL verifiers can inspect limits, spend, and remaining balances directly:

```sql
SELECT p.reference, b.limit_amount, b.spent_amount,
       b.limit_amount - b.spent_amount AS remaining_amount
FROM order_budgets b JOIN purchase_orders p ON p.id = b.order_id;
```
