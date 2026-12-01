# Step 4 — Models and Prediction Engine

This stage trains the models and turns them into something an app can use. It has three notebooks, to be run in this order:

| Order | Folder | Notebook | What it does |
|---|---|---|---|
| 1 | [`Baseline_Models`](Baseline_Models) | `04a_baseline_models.ipynb` | 80/20 split; Linear and Logistic Regression baselines |
| 2 | [`Random_Forest`](Random_Forest) | `04b_random_forest.ipynb` | Random Forest (100 trees), compared with the baselines |
| 3 | [`Prediction_Engine`](Prediction_Engine) | `05_prediction_engine.ipynb` | Turns slider answers into a full report; writes `src/prediction_engine.py` |

The trained models are saved in the project's top-level [`models/`](../../models) folder.
