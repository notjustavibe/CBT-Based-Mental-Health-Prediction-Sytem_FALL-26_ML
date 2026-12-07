# Step 7 — Saved Report History

**Notebook:** [`08_history_viewer.ipynb`](08_history_viewer.ipynb) · **Part 9 of 9** of the MindCheck pipeline

## What this step does
Reads all saved reports from `mindcheck.db` and shows them as a table.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | `mindcheck.db` (rows are added by Step 6). |
| **Produces** | A table of past assessments (id, date, name, country, risk labels, score, confidence). |

## How it works
- `db.list_assessments()` returns rows, newest first.
- They are converted to a pandas DataFrame with `dict(row)` and displayed.

## Key ideas to explain
- Persistence: results survive after the notebook is closed.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
