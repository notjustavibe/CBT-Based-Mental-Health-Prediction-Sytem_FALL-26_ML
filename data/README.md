# Data

Everything the pipeline reads or creates lives in this folder.

| Folder | Contents | Committed to GitHub? |
|---|---|---|
| [`raw/`](raw) | The two original CSV files | Yes |
| [`interim/`](interim) | The fixed 30,000-person sample made in Step 2 | No (regenerated) |
| [`processed/`](processed) | Master table, train/test split, baseline scores | Yes |

## The two datasets

| File | Rows | Source | Licence |
|---|---|---|---|
| `survey.csv` | 1,259 | OSMI "Mental Health in Tech Survey" (2014), published by Open Sourcing Mental Illness on Kaggle and figshare | CC BY-SA 4.0 |
| `Mental_Health_Dataset.csv` | 292,364 | "Mental Health Dataset" (Kaggle); a public copy is also on Zenodo (record 11203863) | CC BY 4.0 on Zenodo; check the Kaggle page for the copy you used |

Both licences allow sharing **if you credit the authors**. Keep this table when you publish the CSVs, and link to the original pages.

`Mental_Health_Dataset.csv` is roughly 30 MB, which is under GitHub's 100 MB per-file limit, so it can be committed as is.

If you want to replace a file, use the same file name and column names; Step 2 warns you when the row count differs from the one the project was built with.
