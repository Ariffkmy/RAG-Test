---
module: Quality
title: Quality Inspections and Non-Conformance
type: process
tags: [quality, inspection, NCR, hold]
---

# Quality Inspections and Non-Conformance

## Inspection types
- **Incoming** – on goods receipt of purchased material (`Quality.SUB_Inspection_CreateIncoming`).
- **In-process** – every N pieces as defined on the inspection plan (`Quality.InspectionPlan.FrequencyQty`).
- **Final** – when a work order completes (`Quality.SUB_Inspection_CreateFinal`).

## Inspection flow
1. An inspection (`Quality.Inspection`) is created with status **Open** and its characteristics are
   copied from the active `Quality.InspectionPlan` of the product.
2. The inspector records measurements on `Quality.Inspection_Execute`. Each
   `Quality.MeasurementResult` is compared to `LowerLimit` / `UpperLimit` of its characteristic.
3. `ACT_Inspection_Finish` sets the result to **Passed** if all characteristics are in tolerance,
   otherwise **Failed**.
4. A failed inspection automatically creates a Non-Conformance Report (`Quality.NCR`) via
   `SUB_NCR_CreateFromInspection` and puts the related batch on quality hold
   (`Inventory.SUB_Batch_SetQualityHold`). For a final inspection the work order goes **OnHold**.

## NCR disposition
The quality engineer chooses a disposition on `Quality.NCR_Detail`: **UseAsIs**, **Rework**, **Scrap**
or **ReturnToSupplier**. `ACT_NCR_Close` releases the batch hold for UseAsIs/Rework and books scrap
through `Inventory.SUB_StockMovement_Scrap` for Scrap.

## Roles
- `Quality.Inspector` – executes inspections.
- `Quality.QualityEngineer` – maintains inspection plans, decides NCR disposition.
