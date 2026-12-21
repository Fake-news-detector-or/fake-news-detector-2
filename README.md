# Fake News Detector

The backend source files and model artifacts are grouped in `python_project\`. The user interface is in `web\`, the original ISOT CSV files are in `data\ISOT\`, and the retraining script is in `experiments\`.

From the repository root:

```powershell
python -m pip install -r python_project\requirements.txt
python app.py
```

Open [http://127.0.0.1:5097](http://127.0.0.1:5097). See [`python_project/README.md`](python_project/README.md) for the model evaluation, limitations, and retraining details.
