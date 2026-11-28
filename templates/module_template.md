---
# Copy this file to knowledge/<ModuleName>/<topic>.md and fill it in.
# Anything you write here becomes searchable by the chatbot.
module: ModuleName          # Mendix module name (defaults to the folder name)
title: Process or topic name
type: process               # process | module | entity | integration | faq | runbook
tags: [production, status]
---

# Process or topic name

## Purpose
What business problem this module/process solves, who uses it (roles), and when.

## Process flow
1. Step 1 – who does what, on which page (e.g. `Production.WorkOrder_Overview`).
2. Step 2 – which microflow runs (e.g. `ACT_WorkOrder_Release`) and what it checks.
3. Step 3 – resulting status change / integration call.

## Statuses
| Status | Meaning | Set by |
|---|---|---|
| Draft | ... | `ACT_...` |

## Domain model
- `Module.Entity` – meaning. Key attributes: `Attr1` (type), `Attr2` (type).
- Associations: `Module.Entity_Other` (1–*).

## Microflows / nanoflows
- `ACT_...` – what it does, called from where, validations.
- `SUB_...` – reusable logic.
- Scheduled event `SE_...` – runs every X, does Y.

## Pages
- `Module.Page_Name` – what the user sees/does.

## Integrations
- REST/OData/SAP/MES/PLC calls, mappings, direction, frequency, error handling.

## Business rules & validations
- Rule – where it is enforced.

## Known issues / FAQ
- Q: ... A: ...
