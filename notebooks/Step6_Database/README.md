# Step 6 — SQLite Database

**Notebook:** [`06_database.ipynb`](06_database.ipynb) · **Part 6 of 9** of the MindCheck pipeline

## What this step does
Creates a local SQLite database (`mindcheck.db`) and a demo user so every report can be saved and looked up later.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | `src/db.py` (the SQLite helper). |
| **Produces** | `mindcheck.db` in the repo root, containing a `users` table and an `assessments` table. |

## How it works
- `db.init_db()` creates the tables if they do not exist.
- `db.create_user()` / `db.get_user_by_username()` manage the demo user `beginner_explorer`.
- Reports are saved later by `db.save_assessment()` and read back by `db.list_assessments()`.
- `mindcheck.db` is in `.gitignore` because it holds personal data.

## Key ideas to explain
- Why a database instead of a CSV.
- Two tables linked by `user_id`.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
