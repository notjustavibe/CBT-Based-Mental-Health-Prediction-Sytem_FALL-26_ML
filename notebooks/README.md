# notebooks/

All MindCheck notebooks live here, one folder per step. Run them in order, or use the combined notebook in `Step8_Complete_Pipeline_Notebook`.

| Step | Folder | Notebook |
|---|---|---|
| 1 | [`Step1_Setup_and_Imports`](Step1_Setup_and_Imports) | `01_setup_and_imports.ipynb` |
| 2 | [`Step2_Load_Datasets_and_CSV`](Step2_Load_Datasets_and_CSV) | `02_load_data.ipynb` |
| 3 | [`Step3_Feature_Engineering`](Step3_Feature_Engineering) | `03_feature_engineering.ipynb` |
| 4A | [`Step4_Models_and_Prediction_Engine/Baseline_Models`](Step4_Models_and_Prediction_Engine/Baseline_Models) | `04a_baseline_models.ipynb` |
| 4B | [`Step4_Models_and_Prediction_Engine/Random_Forest`](Step4_Models_and_Prediction_Engine/Random_Forest) | `04b_random_forest.ipynb` |
| 4C | [`Step4_Models_and_Prediction_Engine/Prediction_Engine`](Step4_Models_and_Prediction_Engine/Prediction_Engine) | `05_prediction_engine.ipynb` |
| 5 | [`Step5_Database`](Step5_Database) | `06_database.ipynb` |
| 6 | [`Step6_Interactive_CBT_Report`](Step6_Interactive_CBT_Report) | `07_interactive_report.ipynb` |
| 7 | [`Step7_History_Viewer`](Step7_History_Viewer) | `08_history_viewer.ipynb` |
| 8 | [`Step8_Complete_Pipeline_Notebook`](Step8_Complete_Pipeline_Notebook) | `MindCheck_Full_Pipeline.ipynb` |

Every notebook finds the project root (the folder holding `src/` and `requirements.txt`) by walking up from where it is opened, so the extra `notebooks/` level changes nothing. Data, models and helper code stay in the top-level [`data/`](../data), [`models/`](../models) and [`src/`](../src) folders.
