# Step 7 — Interactive Control Panel

**Notebook:** [`07_interactive_report.ipynb`](07_interactive_report.ipynb) · **Part 7 of 9** of the MindCheck pipeline

## What this step does
An interactive form built with `ipywidgets`. Move sliders, pick dropdown options, click the button, and a colourful report card appears and is saved to the database.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | Both models, `src/prediction_engine.py`, `src/db.py`. |
| **Produces** | Live report cards and a new saved row in `mindcheck.db` for every click. |

## How it works
- Dropdowns collect gender, age group, country, occupation and similar; sliders (1–5) collect feelings.
- The button runs `create_full_patient_report()`, saves with `db.save_assessment()`, then draws an HTML report card and two bar charts (tree votes and domain scores).
- Pakistan users also see the helpline table.
- The report card shows each model's test accuracy from its saved file.

## Key ideas to explain
- Widgets connect the model to non-technical users.
- Tree-vote percentages show model confidence.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.

If the widgets do not appear in JupyterLab, run `pip install ipywidgets` and restart the kernel.
