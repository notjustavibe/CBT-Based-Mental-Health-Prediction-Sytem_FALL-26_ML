# src/

Reusable Python code shared by the notebooks.

| File | Purpose |
|---|---|
| `prediction_engine.py` | Converts slider answers to the 19 model features, runs both models, builds the report (domain scores, advice, helplines). Written by notebook 05. |
| `db.py` | SQLite helper: `init_db`, `create_user`, `get_user`, `get_user_by_username`, `save_assessment`, `list_assessments`, `get_assessment`. Used by notebooks 06, 07 and 08. |

Notebooks add this folder to `sys.path` and use `import prediction_engine` and `import db`.
