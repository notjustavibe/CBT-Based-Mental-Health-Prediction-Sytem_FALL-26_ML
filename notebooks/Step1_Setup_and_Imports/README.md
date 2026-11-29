# Step 1 — Setup & Auto-Installer

**Notebook:** [`01_setup_and_imports.ipynb`](01_setup_and_imports.ipynb) · **Part 1 of 9** of the MindCheck pipeline

## What this step does
Checks that every Python library the project needs is installed, and installs any that are missing, so the notebook never crashes with `ModuleNotFoundError`. It then imports everything and creates the project folders.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | Nothing — this is the starting point. |
| **Produces** | Installed libraries and the `data/interim`, `data/processed` and `models` folders. |

## How it works
- `install_and_check_packages()` loops over a dictionary of `{import name: pip name}`.
- It tries `importlib.import_module`; on `ImportError` it runs `pip install` through `subprocess`.
- Libraries covered: numpy, pandas, matplotlib, seaborn, scikit-learn, joblib, ipywidgets.
- A paths cell defines `RAW_DIR`, `INTERIM_DIR`, `PROCESSED_DIR`, `MODELS_DIR`, `SRC_DIR`.

## Key ideas to explain
- Why `import name` and `pip name` can differ (`sklearn` vs `scikit-learn`).
- Fail-safe design: check first, install only if needed.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
