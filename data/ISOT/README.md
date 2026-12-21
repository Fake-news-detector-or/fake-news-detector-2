# ISOT source data

`Fake.csv` and `True.csv` are the original article files extracted from the supplied ISOT archive. The training script maps `Fake.csv` to label `1` and `True.csv` to label `0`.

The labels are the dataset's categories, not an independent fact-check of each article. ISOT reflects the sources, topics, and time period represented in its collection; test scores should not be read as proof of performance on new publishers or current news.

To retrain the live character SVM from the repository root, run:

```powershell
python experiments\retrain_char_svm.py
```
