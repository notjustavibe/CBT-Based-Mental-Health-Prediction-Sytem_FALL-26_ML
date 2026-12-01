# models/

Trained models saved with `joblib`. Each file holds a dictionary:

```python
{"model": <trained model>, "accuracy": <test accuracy %>, "columns": [19 feature names], "trained_at": <timestamp>}
```

| File | Created by | Description |
|---|---|---|
| `logistic_regression_model.pkl` | Step 4A | Baseline Logistic Regression |
| `random_forest_model.pkl` | Step 4B | Random Forest, 100 trees |
| `model.pkl` | Step 4B | Copy of the Random Forest under the name a web app expects |

Load one with:
```python
import joblib
package = joblib.load("models/random_forest_model.pkl")
model = package["model"]
```

Pickle files depend on the scikit-learn version used to create them. If loading fails after upgrading, re-run Steps 4A and 4B.
