# Breast Cancer SVM Explorer

An educational Streamlit application for three separate breast-cancer classification experiments:

- **Wisconsin Diagnostic:** benign vs malignant using cell-nucleus measurements.
- **Coimbra:** healthy control vs patient using blood and body measurements.
- **UCTH Calabar:** benign vs malignant using clinical and demographic variables.

The datasets answer different questions. The app presents their predictions and metrics separately; it does not combine their results. It is an educational research demonstration, not a medical device or clinical decision tool.

## Run locally

From this folder, install dependencies and start the app:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

On first launch, the app downloads the two UCI datasets, reads the bundled UCTH CSV from `dataset/ucth_breast_cancer_dataset.csv`, runs the model comparisons, and saves the fitted bundles in `models/`. Training all three experiments can take a few minutes. The UCTH CSV is included under the dataset's CC BY 4.0 license with attribution below.

## UCTH source and method

The UCTH Calabar experiment follows the companion notebook: a stratified 80/20 train/test split (`random_state=42`), stratified five-fold cross-validation on the training portion, and a comparison of no feature selection, SelectKBest, and RFE with linear and RBF SVMs. Model selection uses malignant recall. Numeric and categorical preprocessing is kept inside the pipeline to prevent test-data leakage.

The dataset contains 213 records from one hospital. Its held-out test set is small, and fields such as metastasis and invasive nodes may be recorded after diagnostic assessment. Results are preliminary and should not be interpreted as early-screening or medical advice.

**Data citation:** Eteng, I., Bisong, E., Fagbola, T., Ibrahim, M., Udosen, J., & Akpotuzor, S. (2023). *UCTH Breast Cancer Dataset* (Version 2). Mendeley Data. https://doi.org/10.17632/63fpbc9cm4.2. Licensed under CC BY 4.0.
