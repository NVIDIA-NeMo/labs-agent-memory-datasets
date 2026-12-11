# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public tool results, independent of persistent table models."""

from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, JsonValue


class CurrentDateResult(BaseModel):
    current_date: date = Field(description="The shared simulated business date.")


class OrderResult(CurrentDateResult):
    id: UUID
    reference: str
    purpose: str
    due_on: date
    kit_id: str | None
    vendor_id: UUID
    site_id: UUID
    vendor_name: str
    site_name: str


class OrderLineResult(BaseModel):
    order_id: UUID
    sku: str
    ordered_units: int
    reported_ready_units: int
    vendor_ready_on: date
    supply_mode: Literal["stock", "custom"]
    unallocated_units: int
    received_units: int


class ShipmentResult(BaseModel):
    id: int
    order_id: UUID
    collection_on: date
    mode: Literal["freight", "parcel"]
    service: Literal["standard", "express"]
    entrance: str
    appointment_id: int | None
    status: Literal[
        "planned",
        "collection_failed",
        "in_transit",
        "delivery_failed",
        "received",
        "cancelled",
    ]
    arrival_on: date | None
    received_on: date | None


class ShipmentPartsResult(ShipmentResult):
    parts: dict[str, int]


class OrderDetailsResult(OrderResult):
    kit_components: dict[str, int]
    lines: list[OrderLineResult]
    complete_kits_received: int
    shipments: list[ShipmentPartsResult]


class SiteResult(BaseModel):
    id: UUID
    name: str
    address: str
    purchasing_entrance: str
    freight_entrance: str
    freight_appointment_required: bool


class FailureCharges(BaseModel):
    collection_failed: int
    delivery_failed: int


class TransportServiceResult(BaseModel):
    mode: Literal["freight", "parcel"]
    service: Literal["standard", "express"]
    transit_days: int
    charge: int
    pricing: Literal["per_shipment", "per_unit"]
    currency: Literal["USD"]
    failure_charges: FailureCharges


class ReceivingSlotResult(BaseModel):
    id: int
    site_id: UUID
    on: date
    freight_entrance: str
    appointment_required: bool


class EventResult(BaseModel):
    id: int
    shipment_id: int
    on: date
    code: Literal[
        "planned",
        "amended",
        "cancelled",
        "collection_failed",
        "collected",
        "delivery_failed",
        "received",
    ]
    charge: int


class ShipmentEventResult(EventResult):
    details_json: str = Field(
        description="A JSON object with event-specific planning or attempt details."
    )


class ShipmentHistoryEventResult(EventResult):
    details: dict[str, JsonValue]


class ShipmentActionResult(ShipmentResult):
    event: ShipmentEventResult | None = None


class ShipmentAdvanceResult(ShipmentActionResult, CurrentDateResult):
    """A shipment and its business date after the requested advancement."""
