# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic shipment attempts with a simulated calendar and retained events."""

import json
from datetime import date, timedelta
from typing import Literal, Self
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import CheckConstraint, MetaData, String, UniqueConstraint
from sqlmodel import Field as ColumnField
from sqlmodel import SQLModel, select

from nemo_memory_datasets.tool_servers import (
    SqliteSeed,
    SqliteStateStore,
    index_by_ref,
    resolve_refs,
)

CURRENCY = "USD"
# Freight bills each shipment; parcels bill each unit shipped and arrive sooner.
TRANSPORT_RATES = {
    "freight": {
        "pricing": "per_shipment",
        "services": {
            "standard": {"transit_days": 3, "charge": 450},
            "express": {"transit_days": 2, "charge": 1100},
        },
        "failure_charges": {"collection_failed": 250, "delivery_failed": 400},
    },
    "parcel": {
        "pricing": "per_unit",
        "services": {
            "standard": {"transit_days": 2, "charge": 15},
            "express": {"transit_days": 1, "charge": 40},
        },
        "failure_charges": {"collection_failed": 20, "delivery_failed": 35},
    },
}


class SupplyModel(SQLModel):
    metadata = MetaData()
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class VendorBase(SupplyModel):
    name: str = Field(min_length=1)
    custom_inspection_days: int = Field(
        default=0,
        ge=0,
        le=14,
        description=(
            "Calendar days after reported readiness before this vendor's custom goods can be collected. "
            "Choose distinct delays for vendors whose custom goods appear in this scenario, using the 0-14 day range. "
            "Include vendors with no delay and vendors with longer delays when the task permits. "
            "Keep each vendor's delay consistent across its orders. Stock goods always have no inspection delay."
        ),
    )


class VendorGeneration(VendorBase):
    ref: str = Field(
        description="Temporary label unique within vendors, such as vendor_a. Do not use a UUID. IDs are derived later."
    )


class Vendor(VendorBase, table=True):
    __tablename__ = "vendors"
    __table_args__ = (
        UniqueConstraint("name"),
        CheckConstraint("custom_inspection_days BETWEEN 0 AND 14"),
    )
    id: UUID = ColumnField(primary_key=True)


class SiteBase(SupplyModel):
    name: str = Field(min_length=1)
    address: str = Field(min_length=1)
    purchasing_entrance: str = Field(min_length=1)
    freight_entrance: str = Field(min_length=1)
    freight_appointment_required: bool = True


class SiteGeneration(SiteBase):
    ref: str = Field(
        description="Temporary label unique within sites, such as site_a. Do not use a UUID. IDs are derived later."
    )


class Site(SiteBase, table=True):
    __tablename__ = "sites"
    __table_args__ = (
        UniqueConstraint("name"),
        CheckConstraint("freight_appointment_required IN (0, 1)"),
    )
    id: UUID = ColumnField(primary_key=True)


class KitGeneration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str = Field(
        description="Temporary label unique within kits, such as kit_a. Use a short label instead of a UUID or URI. The stored ID comes from the kit name."
    )
    name: str = Field(min_length=1)
    components: dict[str, int] = Field(
        min_length=1,
        description="SKU to required units per complete kit. Use positive quantities.",
    )


class Kit(SupplyModel, table=True):
    __tablename__ = "kits"
    id: str = ColumnField(primary_key=True)


class KitPart(SupplyModel, table=True):
    __tablename__ = "kit_parts"
    __table_args__ = (CheckConstraint("units > 0"),)
    kit_id: str = ColumnField(primary_key=True, foreign_key="kits.id")
    sku: str = ColumnField(primary_key=True, min_length=1)
    units: int = Field(gt=0)


class LineBase(SupplyModel):
    sku: str = Field(min_length=1)
    ordered_units: int = Field(gt=0)
    reported_ready_units: int = Field(ge=0)
    vendor_ready_on: date
    supply_mode: Literal["stock", "custom"] = ColumnField(sa_type=String)


class OrderBase(SupplyModel):
    reference: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    due_on: date


class OrderGeneration(OrderBase):
    kit_ref: str | None = Field(
        default=None,
        description="Copy an exact ref from kits, such as kit_a. Several orders may use the same kit. Use null for an order without a kit.",
    )
    vendor_ref: str = Field(
        description="Copy an exact ref from vendors. Several orders may use the same vendor. Do not use a UUID."
    )
    site_ref: str = Field(
        description="Copy an exact ref from sites. Several orders may use the same site. Do not use a UUID."
    )
    lines: list[LineBase] = Field(min_length=1)
    transport_budget: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Transport and retry charge limit for this order, only when an explicit "
            "user requirement establishes one. Otherwise use null. This limit is "
            "private verifier state and does not block shipment actions."
        ),
    )


class PurchaseOrder(OrderBase, table=True):
    __tablename__ = "purchase_orders"
    __table_args__ = (UniqueConstraint("reference"),)
    kit_id: str | None = ColumnField(default=None, foreign_key="kits.id")
    id: UUID = ColumnField(primary_key=True)
    vendor_id: UUID = ColumnField(foreign_key="vendors.id")
    site_id: UUID = ColumnField(foreign_key="sites.id")


class OrderBudget(SupplyModel, table=True):
    """Private cumulative accounting for all shipments against one order."""

    __tablename__ = "order_budgets"
    __table_args__ = (
        CheckConstraint("limit_amount IS NULL OR limit_amount >= 0"),
        CheckConstraint("spent_amount >= 0"),
    )
    order_id: UUID = ColumnField(primary_key=True, foreign_key="purchase_orders.id")
    limit_amount: int | None = ColumnField(default=None, ge=0)
    spent_amount: int = ColumnField(default=0, ge=0)


class OrderLine(LineBase, table=True):
    __tablename__ = "order_lines"
    __table_args__ = (
        CheckConstraint(
            "ordered_units > 0 AND reported_ready_units BETWEEN 0 AND ordered_units"
        ),
        CheckConstraint("supply_mode IN ('stock', 'custom')"),
    )
    order_id: UUID = ColumnField(primary_key=True, foreign_key="purchase_orders.id")
    sku: str = ColumnField(primary_key=True)


class Calendar(SupplyModel, table=True):
    __tablename__ = "calendar"
    __table_args__ = (CheckConstraint("id = 1"),)
    id: int = ColumnField(default=1, primary_key=True)
    today: date


class Appointment(SupplyModel, table=True):
    __tablename__ = "appointments"
    __table_args__ = (UniqueConstraint("site_id", "on"),)
    id: int | None = ColumnField(default=None, primary_key=True)
    site_id: UUID = ColumnField(foreign_key="sites.id")
    on: date


class Shipment(SupplyModel, table=True):
    __tablename__ = "shipments"
    __table_args__ = (
        CheckConstraint("mode IN ('freight', 'parcel')"),
        CheckConstraint("service IN ('standard', 'express')"),
        CheckConstraint(
            "status IN ('planned', 'collection_failed', 'in_transit', 'delivery_failed', 'received', 'cancelled')"
        ),
    )
    id: int | None = ColumnField(default=None, primary_key=True)
    order_id: UUID = ColumnField(foreign_key="purchase_orders.id")
    collection_on: date
    mode: str
    service: str
    entrance: str
    appointment_id: int | None = ColumnField(
        default=None, foreign_key="appointments.id"
    )
    status: str = "planned"
    arrival_on: date | None = None
    received_on: date | None = None


class ShipmentPart(SupplyModel, table=True):
    __tablename__ = "shipment_parts"
    __table_args__ = (CheckConstraint("units > 0"),)
    shipment_id: int = ColumnField(primary_key=True, foreign_key="shipments.id")
    sku: str = ColumnField(primary_key=True)
    units: int = Field(gt=0)


class ShipmentEvent(SupplyModel, table=True):
    __tablename__ = "shipment_events"
    __table_args__ = (CheckConstraint("charge >= 0"),)
    id: int | None = ColumnField(default=None, primary_key=True)
    shipment_id: int = ColumnField(foreign_key="shipments.id")
    on: date
    code: str
    charge: int = 0
    details_json: str


class SupplyGeneration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    today: date
    vendors: list[VendorGeneration] = Field(min_length=1)
    sites: list[SiteGeneration] = Field(min_length=1)
    kits: list[KitGeneration] = Field(default_factory=list)
    orders: list[OrderGeneration] = Field(min_length=1)


class SupplySeed(SqliteSeed):
    calendar: list[Calendar] = Field(min_length=1, max_length=1)
    vendors: list[Vendor]
    sites: list[Site]
    kits: list[Kit]
    kit_parts: list[KitPart]
    purchase_orders: list[PurchaseOrder]
    order_budgets: list[OrderBudget]
    order_lines: list[OrderLine]
    appointments: list[Appointment] = Field(default_factory=list)
    shipments: list[Shipment] = Field(default_factory=list)
    shipment_parts: list[ShipmentPart] = Field(default_factory=list)
    shipment_events: list[ShipmentEvent] = Field(default_factory=list)

    @classmethod
    def from_generated(
        cls, generated: SupplyGeneration, *, initial_business_date: str | None = None
    ) -> Self:
        today = (
            date.fromisoformat(initial_business_date)
            if initial_business_date is not None
            else generated.today
        )
        vendors = index_by_ref(
            (
                v.ref,
                Vendor(
                    id=uuid5(NAMESPACE_URL, f"supply/vendor/{v.name}"),
                    **v.model_dump(exclude={"ref"}),
                ),
            )
            for v in generated.vendors
        )
        sites = index_by_ref(
            (
                s.ref,
                Site(
                    id=uuid5(NAMESPACE_URL, f"supply/site/{s.name}"),
                    **s.model_dump(exclude={"ref"}),
                ),
            )
            for s in generated.sites
        )
        kits = index_by_ref((kit.ref, kit) for kit in generated.kits)
        orders, lines, budgets = [], [], []
        for order in generated.orders:
            (vendor,) = resolve_refs([order.vendor_ref], vendors)
            (site,) = resolve_refs([order.site_ref], sites)
            kit_id = None
            if order.kit_ref is not None:
                (kit,) = resolve_refs([order.kit_ref], kits)
                missing = set(kit.components) - {line.sku for line in order.lines}
                if missing:
                    raise ValueError(
                        f"{order.reference} lacks kit components: {sorted(missing)}"
                    )
                kit_id = kit.name
            row = PurchaseOrder(
                id=uuid5(NAMESPACE_URL, f"supply/order/{order.reference}"),
                vendor_id=vendor.id,
                site_id=site.id,
                kit_id=kit_id,
                **order.model_dump(
                    exclude={
                        "vendor_ref",
                        "site_ref",
                        "kit_ref",
                        "lines",
                        "transport_budget",
                    }
                ),
            )
            orders.append(row)
            budgets.append(
                OrderBudget(order_id=row.id, limit_amount=order.transport_budget)
            )
            lines.extend(
                OrderLine(order_id=row.id, **line.model_dump()) for line in order.lines
            )
        return cls(
            calendar=[Calendar(today=today)],
            vendors=list(vendors.values()),
            sites=list(sites.values()),
            kits=[Kit(id=k.name) for k in generated.kits],
            kit_parts=[
                KitPart(kit_id=k.name, sku=sku, units=units)
                for k in generated.kits
                for sku, units in k.components.items()
            ],
            purchase_orders=orders,
            order_budgets=budgets,
            order_lines=lines,
        )


def _get(session, model, key):
    row = session.get(model, key)
    if row is None:
        raise ValueError(f"Unknown {model.__tablename__}: {key}")
    return row


def _record_event(session, shipment_id: int, code: str, details: dict) -> ShipmentEvent:
    event = ShipmentEvent(
        shipment_id=shipment_id,
        on=_get(session, Calendar, 1).today,
        code=code,
        details_json=json.dumps(details, sort_keys=True),
    )
    session.add(event)
    session.flush()
    return event


class SupplyStore(SqliteStateStore[SupplySeed]):
    def get_current_date(self) -> dict:
        with self.session() as session:
            return {"current_date": _get(session, Calendar, 1).today.isoformat()}

    def list_orders(self) -> list[dict]:
        with self.session() as session:
            today = _get(session, Calendar, 1).today.isoformat()
            return [
                dict(
                    order.model_dump(mode="json"),
                    vendor_name=vendor,
                    site_name=site,
                    current_date=today,
                )
                for order, vendor, site in session.exec(
                    select(PurchaseOrder, Vendor.name, Site.name)
                    .join(Vendor, PurchaseOrder.vendor_id == Vendor.id)
                    .join(Site, PurchaseOrder.site_id == Site.id)
                    .order_by(PurchaseOrder.reference)
                )
            ]

    def get_site(self, site_id: UUID) -> dict:
        with self.session() as session:
            return _get(session, Site, site_id).model_dump(mode="json")

    def list_transport_services(self) -> list[dict]:
        return [
            {
                "mode": mode,
                "service": service,
                **terms,
                "pricing": rates["pricing"],
                "currency": CURRENCY,
                "failure_charges": dict(rates["failure_charges"]),
            }
            for mode, rates in TRANSPORT_RATES.items()
            for service, terms in rates["services"].items()
        ]

    def get_order(self, order_id: UUID) -> dict:
        with self.session() as session:
            order = _get(session, PurchaseOrder, order_id)
            shipments = list(
                session.exec(
                    select(Shipment)
                    .where(Shipment.order_id == order_id)
                    .order_by(Shipment.id)
                )
            )
            parts = list(
                session.exec(
                    select(ShipmentPart)
                    .join(Shipment)
                    .where(Shipment.order_id == order_id)
                )
            )
            by_id = {s.id: s for s in shipments}
            received, reserved = {}, {}
            for part in parts:
                if by_id[part.shipment_id].status != "cancelled":
                    reserved[part.sku] = reserved.get(part.sku, 0) + part.units
                if by_id[part.shipment_id].status == "received":
                    received[part.sku] = received.get(part.sku, 0) + part.units
            lines = [
                dict(
                    line.model_dump(mode="json"),
                    unallocated_units=line.reported_ready_units
                    - reserved.get(line.sku, 0),
                    received_units=received.get(line.sku, 0),
                )
                for line in session.exec(
                    select(OrderLine)
                    .where(OrderLine.order_id == order_id)
                    .order_by(OrderLine.sku)
                )
            ]
            bom = (
                list(
                    session.exec(select(KitPart).where(KitPart.kit_id == order.kit_id))
                )
                if order.kit_id
                else []
            )
            return dict(
                order.model_dump(mode="json"),
                vendor_name=_get(session, Vendor, order.vendor_id).name,
                site_name=_get(session, Site, order.site_id).name,
                current_date=_get(session, Calendar, 1).today.isoformat(),
                kit_components={part.sku: part.units for part in bom},
                lines=lines,
                complete_kits_received=min(
                    (received.get(p.sku, 0) // p.units for p in bom), default=0
                ),
                shipments=[
                    dict(
                        s.model_dump(mode="json"),
                        parts={p.sku: p.units for p in parts if p.shipment_id == s.id},
                    )
                    for s in shipments
                ],
            )

    def book_receiving_slot(self, site_id: UUID, on: date) -> dict:
        with self.transaction() as session:
            site = _get(session, Site, site_id)
            if on < _get(session, Calendar, 1).today:
                raise ValueError("Cannot book a past receiving date")
            appointment = session.exec(
                select(Appointment).where(
                    Appointment.site_id == site_id, Appointment.on == on
                )
            ).first()
            if appointment is None:
                appointment = Appointment(site_id=site_id, on=on)
                session.add(appointment)
                session.flush()
            return dict(
                appointment.model_dump(mode="json"),
                freight_entrance=site.freight_entrance,
                appointment_required=site.freight_appointment_required,
            )

    def plan_shipment(
        self,
        order_id: UUID,
        quantities: dict[str, int],
        collection_on: date,
        mode: Literal["freight", "parcel"],
        service: Literal["standard", "express"],
        entrance: str,
        appointment_id: int | None = None,
    ) -> dict:
        with self.transaction() as session:
            _get(session, PurchaseOrder, order_id)
            if collection_on < _get(session, Calendar, 1).today:
                raise ValueError("Cannot schedule collection in the past")
            if not quantities or any(
                type(q) is not int or q <= 0 for q in quantities.values()
            ):
                raise ValueError("Shipment quantities must be positive integers")
            if appointment_id is not None:
                _get(session, Appointment, appointment_id)
            for sku, units in quantities.items():
                line = _get(session, OrderLine, (order_id, sku))
                reserved = sum(
                    session.exec(
                        select(ShipmentPart.units)
                        .join(Shipment)
                        .where(
                            Shipment.order_id == order_id,
                            ShipmentPart.sku == sku,
                            Shipment.status != "cancelled",
                        )
                    )
                )
                if units + reserved > line.reported_ready_units:
                    raise ValueError(
                        f"Insufficient unallocated reported-ready units for {sku}"
                    )
            shipment = Shipment(
                order_id=order_id,
                collection_on=collection_on,
                mode=mode,
                service=service,
                entrance=entrance,
                appointment_id=appointment_id,
            )
            session.add(shipment)
            session.flush()
            session.add_all(
                ShipmentPart(shipment_id=shipment.id, sku=sku, units=units)
                for sku, units in quantities.items()
            )
            event = _record_event(
                session,
                shipment.id,
                "planned",
                {
                    "quantities": quantities,
                    "collection_on": collection_on.isoformat(),
                    "entrance": entrance,
                    "appointment_id": appointment_id,
                },
            )
            return dict(
                shipment.model_dump(mode="json"), event=event.model_dump(mode="json")
            )

    def amend_shipment(
        self,
        shipment_id: int,
        entrance: str | None = None,
        appointment_id: int | None = None,
        collection_on: date | None = None,
    ) -> dict:
        with self.transaction() as session:
            shipment = _get(session, Shipment, shipment_id)
            if shipment.status in {"received", "cancelled"}:
                raise ValueError("Cannot amend a closed shipment")
            if collection_on is not None:
                if shipment.status not in {"planned", "collection_failed"}:
                    raise ValueError("Collection already occurred")
                if collection_on < _get(session, Calendar, 1).today:
                    raise ValueError("Cannot schedule collection in the past")
                shipment.collection_on = collection_on
            if entrance is not None:
                shipment.entrance = entrance
            if appointment_id is not None:
                _get(session, Appointment, appointment_id)
                shipment.appointment_id = appointment_id
            changes = {
                key: value
                for key, value in {
                    "entrance": entrance,
                    "appointment_id": appointment_id,
                    "collection_on": collection_on and collection_on.isoformat(),
                }.items()
                if value is not None
            }
            if not changes:
                return shipment.model_dump(mode="json")
            event = _record_event(session, shipment_id, "amended", changes)
            return dict(
                shipment.model_dump(mode="json"), event=event.model_dump(mode="json")
            )

    def cancel_shipment(self, shipment_id: int) -> dict:
        with self.transaction() as session:
            shipment = _get(session, Shipment, shipment_id)
            if shipment.status == "cancelled":
                return shipment.model_dump(mode="json")
            if shipment.status not in {"planned", "collection_failed"}:
                raise ValueError("Cannot cancel a collected shipment")
            shipment.status = "cancelled"
            event = _record_event(session, shipment_id, "cancelled", {})
            return dict(
                shipment.model_dump(mode="json"), event=event.model_dump(mode="json")
            )

    def advance_shipment(self, shipment_id: int) -> dict:
        with self.transaction() as session:
            shipment = _get(session, Shipment, shipment_id)
            calendar = _get(session, Calendar, 1)
            if shipment.status in {"received", "cancelled"}:
                return dict(
                    shipment.model_dump(mode="json"),
                    current_date=calendar.today.isoformat(),
                )
            order = _get(session, PurchaseOrder, shipment.order_id)
            vendor = _get(session, Vendor, order.vendor_id)
            site = _get(session, Site, order.site_id)
            rates = TRANSPORT_RATES[shipment.mode]
            details, charge = {}, 0
            if shipment.status in {"planned", "collection_failed"}:
                attempt_on = max(calendar.today, shipment.collection_on)
                lines = session.exec(
                    select(OrderLine)
                    .join(
                        ShipmentPart,
                        (ShipmentPart.sku == OrderLine.sku)
                        & (ShipmentPart.shipment_id == shipment_id),
                    )
                    .where(OrderLine.order_id == order.id)
                ).all()
                ready_on = max(
                    line.vendor_ready_on
                    + timedelta(
                        days=vendor.custom_inspection_days
                        if line.supply_mode == "custom"
                        else 0
                    )
                    for line in lines
                )
                if attempt_on < ready_on:
                    shipment.status, code, charge = (
                        "collection_failed",
                        "collection_failed",
                        rates["failure_charges"]["collection_failed"],
                    )
                    if any(line.vendor_ready_on > attempt_on for line in lines):
                        reason = f"{vendor.name}: components in this shipment are not yet reported ready."
                    else:
                        reason = f"{vendor.name}: production completion was reported, but inspection for this shipment is not complete."
                    details = {
                        "earliest_collection_on": ready_on.isoformat(),
                        "reason": reason,
                    }
                else:
                    service = rates["services"][shipment.service]
                    shipment.status, code = "in_transit", "collected"
                    shipment.arrival_on = attempt_on + timedelta(
                        days=service["transit_days"]
                    )
                    billed = (
                        sum(
                            session.exec(
                                select(ShipmentPart.units).where(
                                    ShipmentPart.shipment_id == shipment_id
                                )
                            )
                        )
                        if rates["pricing"] == "per_unit"
                        else 1
                    )
                    charge = service["charge"] * billed
                    details = {"arrival_on": shipment.arrival_on.isoformat()}
            else:
                attempt_on = max(calendar.today, shipment.arrival_on)
                freight = shipment.mode == "freight"
                appointment = (
                    session.get(Appointment, shipment.appointment_id)
                    if shipment.appointment_id
                    else None
                )
                correct_slot = (
                    appointment is not None
                    and appointment.site_id == site.id
                    and appointment.on == attempt_on
                )
                entrance = (
                    site.freight_entrance if freight else site.purchasing_entrance
                )
                if shipment.entrance != entrance or (
                    freight and site.freight_appointment_required and not correct_slot
                ):
                    shipment.status, code, charge = (
                        "delivery_failed",
                        "delivery_failed",
                        rates["failure_charges"]["delivery_failed"],
                    )
                    shipment.arrival_on = attempt_on + timedelta(days=1)
                    details = {
                        "reason": "Receiving entrance or appointment did not match this delivery.",
                        "required_entrance": entrance,
                        "appointment_required": freight
                        and site.freight_appointment_required,
                        "retry_on": shipment.arrival_on.isoformat(),
                        "scope": "Freight uses goods receiving; parcels use purchasing reception.",
                    }
                else:
                    shipment.status, code = "received", "received"
                    shipment.received_on = attempt_on
            calendar.today = (
                attempt_on + timedelta(days=1)
                if code.endswith("failed")
                else attempt_on
            )
            event = ShipmentEvent(
                shipment_id=shipment_id,
                on=attempt_on,
                code=code,
                charge=charge,
                details_json=json.dumps(details, sort_keys=True),
            )
            _get(session, OrderBudget, order.id).spent_amount += charge
            session.add(event)
            session.flush()
            return dict(
                shipment.model_dump(mode="json"),
                event=event.model_dump(mode="json"),
                current_date=calendar.today.isoformat(),
            )

    def list_shipment_events(self, order_id: UUID) -> list[dict]:
        with self.session() as session:
            _get(session, PurchaseOrder, order_id)
            return [
                dict(
                    event.model_dump(mode="json", exclude={"details_json"}),
                    details=json.loads(event.details_json),
                )
                for event in session.exec(
                    select(ShipmentEvent)
                    .join(Shipment)
                    .where(Shipment.order_id == order_id)
                    .order_by(ShipmentEvent.id)
                )
            ]
