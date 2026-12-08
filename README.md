# Breast Cancer SVM Explorer

The Streamlit entry point is `app.py` at the repository root. It delegates to the maintained application in `bc_app/app.py` and installs the dependencies from `bc_app/requirements.txt`.

The app presents three separate learning experiments: Wisconsin Diagnostic (benign vs malignant), Coimbra (healthy control vs patient), and UCTH Calabar (benign vs malignant). Metrics are reported separately and must not be pooled across datasets.

On first run, the app trains the model bundles. Wisconsin and Coimbra are retrieved through UCI; UCTH is read from the included `bc_app/dataset/ucth_breast_cancer_dataset.csv` file. The UCTH file is redistributed under CC BY 4.0 with its source citation in `bc_app/README.md`.

Run locally from the repository root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app is an educational demonstration only, not a medical device or clinical decision tool.
