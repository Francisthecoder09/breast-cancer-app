# Breast Cancer SVM Explorer

An educational Streamlit application for four separate breast-related classification experiments:

- **Wisconsin Diagnostic:** benign vs malignant using cell-nucleus measurements.
- **Coimbra:** healthy control vs patient using blood and body measurements.
- **UCTH Calabar:** benign vs malignant using clinical and demographic variables.
- **Korle Bu:** fibroadenoma vs another benign breast condition using age, lump size, site, and lump count. It does not classify cancer.

The datasets answer different questions. The app presents their predictions and metrics separately; it does not combine their results. It is an educational research demonstration, not a medical device or clinical decision tool.

## Run locally

From this folder, install dependencies and start the app:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

On first launch, the app downloads the two UCI datasets, reads the bundled UCTH CSV and Korle Bu SPSS file from `dataset/`, runs the model comparisons, and saves the fitted bundles in `models/`. Training all four experiments can take a few minutes. The public UCTH and Korle Bu dataset files are included under CC BY 4.0 with attribution below.

## UCTH source and method

The UCTH Calabar experiment follows the companion notebook: a stratified 80/20 train/test split (`random_state=42`), stratified five-fold cross-validation on the training portion, and a comparison of no feature selection, SelectKBest, and RFE with linear and RBF SVMs. Model selection uses malignant recall. Numeric and categorical preprocessing is kept inside the pipeline to prevent test-data leakage.

The dataset contains 213 records from one hospital. Its held-out test set is small, and fields such as metastasis and invasive nodes may be recorded after diagnostic assessment. Results are preliminary and should not be interpreted as early-screening or medical advice.

**Data citation:** Eteng, I., Bisong, E., Fagbola, T., Ibrahim, M., Udosen, J., & Akpotuzor, S. (2023). *UCTH Breast Cancer Dataset* (Version 2). Mendeley Data. https://doi.org/10.17632/63fpbc9cm4.2. Licensed under CC BY 4.0.

## Korle Bu source and method

The Korle Bu experiment follows the companion notebook: a stratified 80/20 train/test split (`random_state=42`), stratified five-fold cross-validation on the training portion, and a comparison of no feature selection, SelectKBest, and RFE with linear and RBF SVMs. Model selection uses balanced accuracy because fibroadenoma is more common than the other benign diagnoses. Only age (`RAWAGE`), lump size (`RAWSIZE`), site (`SITE`), and lump count (`SITENUME`) are used as predictors. Diagnosis-indicator columns are excluded to avoid target leakage.

The source contains 2,805 historical records from Korle Bu Teaching Hospital covering 2006–2013. The target is fibroadenoma versus all other benign breast conditions; this model does not detect or rule out cancer. Results are exploratory and should not be used for medical decisions.

**Data citation:** Gyan, E., Quayson, S., Derkyi-Kwarteng, L., Darkwa, A. A., Brown, A., Akakpo, P. K., & Derkyi-Kwarteng, A. (2019). *Data for: Benign breast conditions: An eight-year single-centre histopathological review of cases at the Korle-Bu Teaching Hospital, Ghana* (Version 1). Mendeley Data. https://doi.org/10.17632/893hg9bgg9.1. Licensed under CC BY 4.0.
