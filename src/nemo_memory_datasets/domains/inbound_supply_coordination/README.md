# Inbound supply coordination

`inbound-supply-coordination` simulates purchase orders, component allocation, shipment attempts, receiving appointments, and receipts so agents must learn vendor inspection delays and customer allocation rules across deliveries. Its scenario sampler varies three operation families (`dispatch_readiness`, `kit_allocation`, and `combined_recovery`) along with narrower workflow variants and an initial simulated business date.

## Usage

Generate candidates from the repository root with your model configuration, and supply the `nemo-memory-datasets` wheel for qualification or Harbor conversion:

```bash
uv run --frozen nemo-memory-datasets generate \
  --domain inbound-supply-coordination \
  --model-config model-setup.yaml
```

The initial generation schema supplies vendors, sites, kit components, and purchase orders; seed finalization derives stable IDs and leaves appointments, shipments, and events empty.

## MCP tools

The domain exposes eleven MCP tools with explicit response models:

| Tool | Purpose |
| --- | --- |
| `get_current_date` | Reads the shared simulated business date without advancing it. |
| `list_orders` | Lists purchase orders with vendor and site identities and the current business date. |
| `get_order` | Returns component readiness, kit requirements, and shipment details for one order. |
| `get_site` | Returns purchasing and freight entrances plus receiving appointment rules for a site. |
| `list_transport_services` | Lists USD rates, transit times, and failure charges by mode and service (freight charges per shipment; parcels charge per unit shipped and arrive sooner). |
| `plan_shipment` | Reserves components within an order and schedules a shipment. |
| `amend_shipment` | Updates an open shipment's receiving details or uncollected schedule. |
| `cancel_shipment` | Cancels an uncollected shipment and releases its reserved components. |
| `book_receiving_slot` | Books a receiving appointment for a freight delivery date at a site. |
| `advance_shipment` | Executes one collection or delivery attempt and returns the updated `current_date` (failed attempts add one calendar day and a failure charge). |
| `list_shipment_events` | Returns retained plans, amendments, cancellations, attempts, charges, and receipts in event order (`shipment_events.id` orders same-day actions), remaining readable across sessions. |

## Environment mechanics

Orders have fixed vendors, destinations, and reported component quantities. Freight deliveries use the site's freight entrance (and an appointment for the delivery day when required), whereas parcels use purchasing reception without freight appointments.

- **Hidden vendor inspection delays:** Stock goods are collectible on their reported readiness date, while custom goods become collectible after reported readiness plus a fixed per-vendor delay (0–14 calendar days) that isn't exposed by lookup tools—failed collections report that shipment's earliest collection date instead.
- **Unenforced customer rules:** Customer instructions define allocation, complete-kit, reserve, and partial-delivery rules, while shipment tools accept loose components without enforcing them.
- **Shared simulated calendar:** Only `advance_shipment` moves `current_date` forward (planning, amendments, cancellations, bookings, and lookups leave the calendar unchanged); system wall-clock time reflects only the execution environment.

## Private cost and budget accounting

Each order has a private `order_budgets` row whose `spent_amount` starts at zero and increments with actual transport and failed-attempt charges in the same transaction as each shipment event. Planning and booking incur no charge, cancellations preserve prior charges, and repeated calls on a completed shipment do not charge again.

Generation inputs can also set an optional cumulative `transport_budget` (`null` means unrestricted). Tools still allow physically valid actions that exceed the budget so the verifier can grade budget compliance directly. Business tools expose service prices and per-event charges but hide `limit_amount` and cumulative `spent_amount`, which SQL verifiers can query directly:

```sql
SELECT p.reference, b.limit_amount, b.spent_amount,
       b.limit_amount - b.spent_amount AS remaining_amount
FROM order_budgets b JOIN purchase_orders p ON p.id = b.order_id;
```
