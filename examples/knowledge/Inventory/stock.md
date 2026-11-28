---
module: Inventory
title: Stock, Reservations and Goods Movements
type: module
tags: [inventory, stock, reservation, batch]
---

# Stock, Reservations and Goods Movements

## Domain model
- `Inventory.StockItem` – quantity of a product in a `Inventory.StorageLocation`, per `Inventory.Batch`.
  Attributes: `OnHandQty`, `ReservedQty`, `AvailableQty` (calculated: OnHand − Reserved).
- `Inventory.Batch` – `BatchNumber`, `ExpiryDate`, `QualityStatus` (ENUM_BatchQualityStatus: Free, Hold, Blocked).
- `Inventory.StockMovement` – audit trail of every movement: `MovementType`
  (GoodsReceipt, GoodsIssue, Transfer, Scrap, Adjustment), `Qty`, `Reference`.
- `Inventory.Reservation` – reserved quantity for a work order component.

## Material reservation (`SUB_ReserveMaterials`)
Called by `Production.ACT_WorkOrder_Release`. For every BOM line it reserves stock FEFO
(first-expired-first-out) from batches with QualityStatus **Free** only. Returns `false` and lists
short components if available quantity is insufficient.

## Goods movements
- Goods receipt for production: `SUB_GoodsReceipt_Post` (creates a new batch, status Hold until the
  final inspection passes).
- Goods issue to production: backflushed on each `Production.ProductionBooking`.
- Physical inventory adjustments: page `Inventory.StockCount_Overview`, microflow `ACT_StockCount_Approve`
  (requires role `Inventory.WarehouseManager`).

## Integration
Stock levels are sent to SAP every 15 minutes by scheduled event `SE_SAP_StockSync`
(`Integration.SUB_SAP_PostStock`, REST, JSON). Failures are logged in `Integration.SyncLog`.
