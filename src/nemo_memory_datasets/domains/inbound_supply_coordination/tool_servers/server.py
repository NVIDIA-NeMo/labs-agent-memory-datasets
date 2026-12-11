# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP business actions for inbound supply coordination."""

from datetime import date
from typing import Literal
from uuid import UUID

from mcp.server.fastmcp import FastMCP

from nemo_memory_datasets.tool_servers import StatefulMcpServer
from nemo_memory_datasets.domains.inbound_supply_coordination.tool_servers.results import (
    CurrentDateResult,
    OrderDetailsResult,
    OrderResult,
    ReceivingSlotResult,
    ShipmentActionResult,
    ShipmentAdvanceResult,
    ShipmentHistoryEventResult,
    SiteResult,
    TransportServiceResult,
)
from nemo_memory_datasets.domains.inbound_supply_coordination.tool_servers.state import (
    SupplyStore,
)


class SupplyServer(StatefulMcpServer[SupplyStore]):
    name = "inbound-supply"

    def register_tools(self, app: FastMCP) -> None:
        for tool in (
            self.get_current_date,
            self.list_orders,
            self.get_order,
            self.get_site,
            self.list_transport_services,
            self.plan_shipment,
            self.amend_shipment,
            self.cancel_shipment,
            self.book_receiving_slot,
            self.advance_shipment,
            self.list_shipment_events,
        ):
            app.add_tool(tool)

    def get_current_date(self) -> CurrentDateResult:
        """Read the shared simulated business date as current_date in YYYY-MM-DD format. Reading leaves the date unchanged; advance_shipment can move it forward."""
        return CurrentDateResult.model_validate(self.store.get_current_date())

    def list_orders(self) -> list[OrderResult]:
        """List purchase orders, their vendors, destinations, purposes, deadlines, and simulated current_date. Use this business calendar for task dates."""
        return [OrderResult.model_validate(order) for order in self.store.list_orders()]

    def get_order(self, order_id: UUID) -> OrderDetailsResult:
        """Read the order's vendor, destination, simulated current_date, kit requirements, component readiness, quantities, shipments, and receipts. Use this business calendar for task dates."""
        return OrderDetailsResult.model_validate(self.store.get_order(order_id))

    def get_site(self, site_id: UUID) -> SiteResult:
        """Read a destination's address, purchasing and freight entrances, and receiving appointment requirements."""
        return SiteResult.model_validate(self.store.get_site(site_id))

    def list_transport_services(self) -> list[TransportServiceResult]:
        """List USD rates by mode and service: freight per shipment, parcels per unit shipped, with calendar-day transit times and failure charges."""
        return [
            TransportServiceResult.model_validate(service)
            for service in self.store.list_transport_services()
        ]

    def plan_shipment(
        self,
        order_id: UUID,
        quantities: dict[str, int],
        collection_on: date,
        mode: Literal["freight", "parcel"],
        service: Literal["standard", "express"],
        entrance: str,
        appointment_id: int | None = None,
    ) -> ShipmentActionResult:
        """Reserve reported-ready components for collection. This records a plan; it does not establish collection or receipt."""
        return ShipmentActionResult.model_validate(
            self.store.plan_shipment(
                order_id,
                quantities,
                collection_on,
                mode,
                service,
                entrance,
                appointment_id,
            )
        )

    def amend_shipment(
        self,
        shipment_id: int,
        entrance: str | None = None,
        appointment_id: int | None = None,
        collection_on: date | None = None,
    ) -> ShipmentActionResult:
        """Correct an open shipment's receiving details or uncollected schedule. Previous attempts and charges remain."""
        return ShipmentActionResult.model_validate(
            self.store.amend_shipment(
                shipment_id, entrance, appointment_id, collection_on
            )
        )

    def cancel_shipment(self, shipment_id: int) -> ShipmentActionResult:
        """Cancel an uncollected shipment and release its components. Previous attempts and charges remain."""
        return ShipmentActionResult.model_validate(
            self.store.cancel_shipment(shipment_id)
        )

    def book_receiving_slot(self, site_id: UUID, on: date) -> ReceivingSlotResult:
        """Book a freight receiving appointment and return the site's freight entrance and appointment requirements."""
        return ReceivingSlotResult.model_validate(
            self.store.book_receiving_slot(site_id, on)
        )

    def advance_shipment(self, shipment_id: int) -> ShipmentAdvanceResult:
        """Run the next collection or delivery attempt and return the updated simulated current_date. Failures consume a calendar day and incur a charge."""
        return ShipmentAdvanceResult.model_validate(
            self.store.advance_shipment(shipment_id)
        )

    def list_shipment_events(self, order_id: UUID) -> list[ShipmentHistoryEventResult]:
        """Inspect an order's retained attempts, diagnostic feedback, transport charges, and receipts."""
        return [
            ShipmentHistoryEventResult.model_validate(event)
            for event in self.store.list_shipment_events(order_id)
        ]


if __name__ == "__main__":
    SupplyServer.main()
