# Step 2 — Loading the Datasets

**Notebook:** [`02_load_data.ipynb`](02_load_data.ipynb) · **Part 2 of 9** of the MindCheck pipeline

## What this step does
Reads the two survey CSV files and takes a fixed random sample of 30,000 people from the large one so the notebook runs quickly on a normal laptop.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | `data/raw/survey.csv` and `data/raw/Mental_Health_Dataset.csv` (see `data/README.md`). |
| **Produces** | `data/interim/global_survey_sample.csv` |

## How it works
- `survey.csv`: 1,259 tech workers.
- `Mental_Health_Dataset.csv`: 292,364 people from many occupations.
- `.sample(30000, random_state=42)` picks the same 30,000 people every run.
- The full table is deleted afterwards (`del` + `gc.collect()`) to free memory.
- A friendly error appears if a CSV is missing from `data/raw/`.

## Key ideas to explain
- Why sample: memory and speed.
- Why `random_state=42`: reproducibility.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
