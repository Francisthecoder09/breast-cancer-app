# Breast Cancer SVM Explorer

The Streamlit entry point is `app.py` at the repository root. It delegates to the maintained application in `bc_app/app.py` and installs the dependencies from `bc_app/requirements.txt`.

The app presents four separate learning experiments: Wisconsin Diagnostic (benign vs malignant), Coimbra (healthy control vs patient), UCTH Calabar (benign vs malignant), and Korle Bu (fibroadenoma vs another benign condition). Metrics are reported separately and must not be pooled across datasets.

On first run, the app trains the model bundles. Wisconsin and Coimbra are retrieved through UCI; UCTH and Korle Bu are read from their bundled files in `bc_app/dataset/`. Both public datasets are redistributed under CC BY 4.0 with source citations in `bc_app/README.md`.

Run locally from the repository root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app is an educational demonstration only, not a medical device or clinical decision tool.
