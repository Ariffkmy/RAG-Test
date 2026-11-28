---
module: Production
title: Work Order Lifecycle
type: process
tags: [work order, production, status, release]
---

# Work Order Lifecycle

## Purpose
Work orders (`Production.WorkOrder`) represent a quantity of a finished product to be produced on a
production line. Planners create them, supervisors release them to the shop floor, and operators
report progress from the operator terminal.

## Process flow
1. The planner creates a work order on page `Production.WorkOrder_NewEdit` (status **Draft**).
   Product, quantity, line and planned start date are mandatory.
2. The planner clicks *Plan*, which runs `ACT_WorkOrder_Plan`. It calls `SUB_WorkOrder_ValidateBOM`
   to check that the product has an active Bill of Materials and sets the status to **Planned**.
3. The supervisor clicks *Release* on `Production.WorkOrder_Overview`, which runs
   `ACT_WorkOrder_Release`. It calls `Inventory.SUB_ReserveMaterials` to reserve all BOM components.
   If any component is short, the release is blocked and a `Production.MaterialShortage` record is
   created. On success the status becomes **Released** and the order is sent to the MES through
   `Integration.SUB_MES_SendWorkOrder`.
4. Operators start the order on the terminal page `Production.Operator_Terminal`
   (`ACT_WorkOrder_Start`, status **InProgress**) and book produced quantities with
   `ACT_ProductionBooking_Create`.
5. When produced quantity ≥ planned quantity, `ACT_WorkOrder_Complete` sets status **Completed**,
   triggers a final quality inspection (`Quality.SUB_Inspection_CreateFinal`) and posts goods receipt
   (`Inventory.SUB_GoodsReceipt_Post`).

## Statuses (enumeration `Production.ENUM_WorkOrderStatus`)
| Status | Meaning | Set by |
|---|---|---|
| Draft | Created, editable | `ACT_WorkOrder_Create` |
| Planned | BOM validated, scheduled | `ACT_WorkOrder_Plan` |
| Released | Materials reserved, sent to MES | `ACT_WorkOrder_Release` |
| InProgress | Started on the line | `ACT_WorkOrder_Start` |
| OnHold | Stopped (quality block or breakdown) | `ACT_WorkOrder_Hold` |
| Completed | Quantity reached, goods received | `ACT_WorkOrder_Complete` |
| Cancelled | Cancelled before start; reservations released | `ACT_WorkOrder_Cancel` |

## Domain model
- `Production.WorkOrder` – `OrderNumber` (String, autonumber prefix WO-), `PlannedQty` (Decimal),
  `ProducedQty` (Decimal), `ScrapQty` (Decimal), `PlannedStart` (DateTime), `Status` (ENUM_WorkOrderStatus).
- `Production.WorkOrder_Product` → `MasterData.Product` (many-to-one).
- `Production.WorkOrder_Line` → `MasterData.ProductionLine` (many-to-one).
- `Production.ProductionBooking` – one record per operator booking: `GoodQty`, `ScrapQty`, `ScrapReason`.

## Business rules
- A work order can only be cancelled in status Draft, Planned or Released.
- Scrap above 5% of planned quantity puts the work order **OnHold** and notifies the quality engineer.
- Scheduled event `SE_WorkOrder_OverdueCheck` runs every hour and flags released orders whose
  planned start is more than 24 hours in the past.
