"""Train both SVM pipelines (same method as the notebooks) and save them for the app.
Run once:  python train_models.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score,
                             balanced_accuracy_score, average_precision_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC

MODEL_DIR = Path(__file__).parent / "models"

UCTH_CSV = Path(__file__).parent / "dataset" / "ucth_breast_cancer_dataset.csv"
KORLE_SAV = Path(__file__).parent / "dataset" / "korle_bu_benign_conditions.sav"
UCTH_NUMERIC_FEATURES = ["Age", "Tumor Size (cm)", "Inv-Nodes"]
UCTH_CATEGORICAL_FEATURES = [
    "Menopause", "Breast", "Metastasis", "Breast Quadrant", "History"
]
UCTH_FEATURES = UCTH_NUMERIC_FEATURES + UCTH_CATEGORICAL_FEATURES
KORLE_NUMERIC_FEATURES = ["RAWAGE", "RAWSIZE"]
KORLE_CATEGORICAL_FEATURES = ["SITE", "SITENUME"]
KORLE_FEATURES = KORLE_NUMERIC_FEATURES + KORLE_CATEGORICAL_FEATURES


def clean_ucth_features(frame):
    """Clean the UCTH predictors while keeping missing values for imputation."""
    cleaned = frame.copy()
    for feature in UCTH_NUMERIC_FEATURES:
        cleaned[feature] = pd.to_numeric(
            cleaned[feature].replace("#", np.nan), errors="coerce"
        )
    for feature in UCTH_CATEGORICAL_FEATURES:
        values = cleaned[feature].astype("string").str.strip()
        values = values.str.replace(r"\.0$", "", regex=True)
        cleaned[feature] = values.astype(object).where(
            values.notna() & values.ne("#"), np.nan
        )
    return cleaned[UCTH_FEATURES]


def clean_korle_features(frame):
    """Standardize the four Korle Bu predictors without using diagnosis fields."""
    aliases = {
        "RAWAGE": ["RAWAGE", "Rawage"],
        "RAWSIZE": ["RAWSIZE", "Rawsize"],
        "SITE": ["SITE", "Site"],
        "SITENUME": ["SITENUME", "Sitenumeracy"],
    }
    columns_by_lowercase = {str(column).casefold(): column for column in frame.columns}
    rename_to_standard = {}
    for standard_name, possible_names in aliases.items():
        source_name = next(
            (columns_by_lowercase[name.casefold()] for name in possible_names
             if name.casefold() in columns_by_lowercase),
            None,
        )
        if source_name is None:
            raise KeyError(
                f"Could not find Korle Bu predictor {standard_name}. "
                f"Available columns: {frame.columns.tolist()}"
            )
        rename_to_standard[source_name] = standard_name

    cleaned = frame[list(rename_to_standard)].rename(columns=rename_to_standard).copy()
    for feature in KORLE_NUMERIC_FEATURES:
        cleaned[feature] = pd.to_numeric(cleaned[feature], errors="coerce")
    for feature in KORLE_CATEGORICAL_FEATURES:
        values = cleaned[feature].astype("string").str.strip()
        values = values.str.replace(r"\.0$", "", regex=True)
        cleaned[feature] = values.astype(object).where(
            values.notna() & values.ne(""), np.nan
        )
    return cleaned[KORLE_FEATURES]


def run_experiment(X, y, scoring, k_values, labels):
    """labels = (negative_name, positive_name). y must be encoded 0/1."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    selectors = [
        ("No selection", "passthrough"),
        ("SelectKBest", SelectKBest(score_func=f_classif)),
        ("RFE", RFE(LinearSVC(dual=False, max_iter=10000, random_state=42))),
    ]
    rows, searches = [], []
    for method, selector in selectors:
        for kernel in ["linear", "rbf"]:
            pipe = Pipeline([("scaler", StandardScaler()),
                             ("selector", selector),
                             ("svm", SVC(kernel=kernel))])
            grid = {"svm__C": [0.1, 1, 10],
                    "svm__class_weight": [None, "balanced"]}
            if kernel == "rbf":
                grid["svm__gamma"] = ["scale", "auto"]
            if method == "SelectKBest":
                grid["selector__k"] = k_values
            elif method == "RFE":
                grid["selector__n_features_to_select"] = k_values

            search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=1)
            search.fit(X_train, y_train)
            best = search.best_estimator_
            pred = best.predict(X_test)
            kept = X_train.shape[1] if method == "No selection" else int(
                best.named_steps["selector"].get_support().sum())
            rows.append({
                "Feature method": method, "SVM kernel": kernel,
                "Features kept": kept, f"CV {scoring}": search.best_score_,
                "Test recall": recall_score(y_test, pred, pos_label=1),
                "Test precision": precision_score(y_test, pred, pos_label=1, zero_division=0),
                "Test false negatives": int(((y_test.to_numpy() == 1) & (pred == 0)).sum()),
            })
            searches.append(search)

    table = pd.DataFrame(rows)
    best_idx = int(table[f"CV {scoring}"].to_numpy().argmax())  # first max wins ties
    model = searches[best_idx].best_estimator_
    pred = model.predict(X_test)
    scores = model.decision_function(X_test)

    sel = model.named_steps["selector"]
    kept_features = (list(X_train.columns[sel.get_support()])
                     if sel != "passthrough" else list(X_train.columns))

    return {
        "model": model,
        "features": list(X.columns),
        "kept_features": kept_features,
        "labels": labels,
        "scoring": scoring,
        "best_config": f"{table.loc[best_idx, 'Feature method']} + {table.loc[best_idx, 'SVM kernel']} SVM",
        "comparison": table,
        "stats": X_train.describe().loc[["min", "max", "50%"]].T.rename(columns={"50%": "median"}),
        "y_test": y_test.to_numpy(), "y_pred": pred, "scores": scores,
        "metrics": {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC AUC": roc_auc_score(y_test, scores),
        },
        "examples": {
            labels[0]: X_test[y_test == 0].iloc[0].to_dict(),
            labels[1]: X_test[y_test == 1].iloc[0].to_dict(),
        },
    }


def run_ucth_experiment(raw_data):
    """Train the mixed-type UCTH experiment using the notebook's workflow."""
    data = raw_data.copy()
    target = data["Diagnosis Result"].astype("string").str.strip().str.title()
    y = target.map({"Benign": 0, "Malignant": 1})
    if y.isna().any():
        unexpected = target[y.isna()].dropna().unique().tolist()
        raise ValueError(f"Unexpected UCTH diagnosis labels: {unexpected}")
    y = y.astype("int64")

    X = clean_ucth_features(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    try:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn before sparse_output was introduced
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), UCTH_NUMERIC_FEATURES),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", one_hot),
            ]), UCTH_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    encoded_count = len(preprocessor.fit(X_train).get_feature_names_out())
    k_values = [k for k in [5, 8, 10] if k <= encoded_count]
    selector_options = [
        ("No selection", "passthrough"),
        ("SelectKBest", SelectKBest(score_func=f_classif)),
        ("RFE", RFE(LinearSVC(dual=False, max_iter=20000, random_state=42))),
    ]

    rows, searches = [], []
    for method, selector in selector_options:
        for kernel in ["linear", "rbf"]:
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("selector", selector),
                ("svm", SVC(kernel=kernel)),
            ])
            parameter_grid = {
                "svm__C": [0.1, 1, 10],
                "svm__class_weight": [None, "balanced"],
            }
            if kernel == "rbf":
                parameter_grid["svm__gamma"] = ["scale", "auto"]
            if method == "SelectKBest":
                parameter_grid["selector__k"] = k_values
            elif method == "RFE":
                parameter_grid["selector__n_features_to_select"] = k_values

            search = GridSearchCV(
                pipeline,
                parameter_grid,
                scoring="recall",
                cv=cv,
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_
            prediction = best.predict(X_test)
            encoded_names = best.named_steps["preprocessor"].get_feature_names_out()
            fitted_selector = best.named_steps["selector"]
            features_kept = (
                len(encoded_names)
                if isinstance(fitted_selector, str)
                else int(fitted_selector.get_support().sum())
            )
            rows.append({
                "Feature method": method,
                "SVM kernel": kernel,
                "Encoded features kept": features_kept,
                "CV malignant recall": search.best_score_,
                "Test accuracy": accuracy_score(y_test, prediction),
                "Test malignant recall": recall_score(y_test, prediction, pos_label=1),
                "Test malignant precision": precision_score(
                    y_test, prediction, pos_label=1, zero_division=0
                ),
                "Test false negatives": int(
                    ((y_test.to_numpy() == 1) & (prediction == 0)).sum()
                ),
            })
            searches.append(search)

    comparison = pd.DataFrame(rows)
    best_idx = int(comparison["CV malignant recall"].to_numpy().argmax())
    model = searches[best_idx].best_estimator_
    prediction = model.predict(X_test)
    scores = model.decision_function(X_test)
    encoded_names = model.named_steps["preprocessor"].get_feature_names_out()
    fitted_selector = model.named_steps["selector"]
    kept_features = (
        list(encoded_names)
        if isinstance(fitted_selector, str)
        else list(encoded_names[fitted_selector.get_support()])
    )

    stats = X_train[UCTH_NUMERIC_FEATURES].agg(["min", "max", "median"]).T
    categories = {
        feature: sorted(X_train[feature].dropna().astype(str).unique().tolist())
        for feature in UCTH_CATEGORICAL_FEATURES
    }
    categorical_defaults = {}
    for feature in UCTH_CATEGORICAL_FEATURES:
        modes = X_train[feature].dropna().mode()
        categorical_defaults[feature] = modes.iloc[0] if len(modes) else None

    # Use training-set summaries for demo profiles, not exact held-out records.
    examples = {}
    for label, name in [(0, "Benign"), (1, "Malignant")]:
        group = X_train.loc[y_train == label]
        example = group[UCTH_NUMERIC_FEATURES].median().to_dict()
        for feature in UCTH_CATEGORICAL_FEATURES:
            modes = group[feature].dropna().mode()
            example[feature] = modes.iloc[0] if len(modes) else None
        examples[name] = example

    false_negatives = int(((y_test.to_numpy() == 1) & (prediction == 0)).sum())
    return {
        "model": model,
        "features": UCTH_FEATURES.copy(),
        "numeric_features": UCTH_NUMERIC_FEATURES.copy(),
        "categorical_features": UCTH_CATEGORICAL_FEATURES.copy(),
        "categories": categories,
        "categorical_defaults": categorical_defaults,
        "kept_features": kept_features,
        "labels": ("Benign", "Malignant"),
        "scoring": "malignant recall",
        "best_config": (
            f"{comparison.loc[best_idx, 'Feature method']} + "
            f"{comparison.loc[best_idx, 'SVM kernel']} SVM"
        ),
        "best_params": searches[best_idx].best_params_,
        "comparison": comparison,
        "stats": stats,
        "y_test": y_test.to_numpy(),
        "y_pred": prediction,
        "scores": scores,
        "metrics": {
            "Accuracy": accuracy_score(y_test, prediction),
            "Balanced accuracy": balanced_accuracy_score(y_test, prediction),
            "Malignant precision": precision_score(
                y_test, prediction, pos_label=1, zero_division=0
            ),
            "Malignant recall": recall_score(y_test, prediction, pos_label=1),
            "Malignant F1": f1_score(y_test, prediction, pos_label=1),
            "ROC AUC": roc_auc_score(y_test, scores),
            "Average precision": average_precision_score(y_test, scores),
            "False negatives": false_negatives,
        },
        "examples": examples,
        "class_counts": target.value_counts().to_dict(),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def run_korle_experiment(raw_data):
    """Train the notebook's fibroadenoma-vs-other-benign Korle Bu experiment."""
    diagnosis_column = next(
        (column for column in raw_data.columns if str(column).casefold() == "bbc"),
        None,
    )
    if diagnosis_column is None:
        raise KeyError(f"Korle Bu diagnosis field BBC is missing: {raw_data.columns.tolist()}")

    diagnosis = raw_data[diagnosis_column].astype("string").str.strip()
    has_diagnosis = diagnosis.notna() & diagnosis.ne("")
    X = clean_korle_features(raw_data.loc[has_diagnosis]).reset_index(drop=True)
    diagnosis = diagnosis.loc[has_diagnosis].reset_index(drop=True)
    y = diagnosis.str.casefold().eq("fibroadenoma").astype("int64")
    if y.nunique() != 2:
        raise ValueError(
            "Korle Bu data must contain both the exact 'Fibroadenoma' label "
            "and at least one other benign diagnosis."
        )

    labels = ("Other benign condition", "Fibroadenoma")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    try:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn before sparse_output was introduced
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse=False)

    def make_preprocessor():
        return ColumnTransformer(
            transformers=[
                ("numeric", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]), KORLE_NUMERIC_FEATURES),
                ("categorical", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", one_hot),
                ]), KORLE_CATEGORICAL_FEATURES),
            ],
            verbose_feature_names_out=False,
        )

    selectors = [
        ("No selection", "passthrough"),
        ("SelectKBest", SelectKBest(score_func=f_classif)),
        ("RFE", RFE(LinearSVC(dual=False, max_iter=10000, random_state=42))),
    ]
    rows, searches = [], []
    for method, selector in selectors:
        for kernel in ["linear", "rbf"]:
            pipeline = Pipeline([
                ("preprocessor", make_preprocessor()),
                ("selector", selector),
                ("svm", SVC(kernel=kernel)),
            ])
            grid = {
                "svm__C": [0.1, 1, 10],
                "svm__class_weight": [None, "balanced"],
            }
            if kernel == "rbf":
                grid["svm__gamma"] = ["scale", "auto"]
            if method == "SelectKBest":
                grid["selector__k"] = [2, 3]
            elif method == "RFE":
                grid["selector__n_features_to_select"] = [2, 3]

            search = GridSearchCV(
                pipeline, grid, scoring="balanced_accuracy", cv=cv,
                n_jobs=1, refit=True,
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_
            prediction = best.predict(X_test)
            transformed_names = best.named_steps["preprocessor"].get_feature_names_out()
            fitted_selector = best.named_steps["selector"]
            kept_count = (
                len(transformed_names)
                if isinstance(fitted_selector, str)
                else int(fitted_selector.get_support().sum())
            )
            rows.append({
                "Feature method": method,
                "SVM kernel": kernel,
                "Features kept": kept_count,
                "CV balanced accuracy": search.best_score_,
                "Test accuracy": accuracy_score(y_test, prediction),
                "Test balanced accuracy": balanced_accuracy_score(y_test, prediction),
                "Fibroadenoma precision": precision_score(
                    y_test, prediction, pos_label=1, zero_division=0
                ),
                "Fibroadenoma recall": recall_score(
                    y_test, prediction, pos_label=1, zero_division=0
                ),
                "Test false negatives": int(((y_test == 1) & (prediction == 0)).sum()),
            })
            searches.append((method, kernel, search))

    comparison = pd.DataFrame(rows)
    best_idx = int(comparison["CV balanced accuracy"].to_numpy().argmax())
    best_method, best_kernel, best_search = searches[best_idx]
    model = best_search.best_estimator_
    prediction = model.predict(X_test)
    scores = model.decision_function(X_test)
    transformed_names = model.named_steps["preprocessor"].get_feature_names_out()
    fitted_selector = model.named_steps["selector"]
    kept_features = (
        list(transformed_names)
        if isinstance(fitted_selector, str)
        else list(transformed_names[fitted_selector.get_support()])
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_prediction = baseline.predict(X_test)
    baseline_comparison = pd.DataFrame([
        {
            "Model": "Majority-class baseline",
            "Test accuracy": accuracy_score(y_test, baseline_prediction),
            "Test balanced accuracy": balanced_accuracy_score(y_test, baseline_prediction),
            "Fibroadenoma recall": recall_score(
                y_test, baseline_prediction, pos_label=1, zero_division=0
            ),
        },
        {
            "Model": f"{best_method} + {best_kernel} SVM",
            "Test accuracy": accuracy_score(y_test, prediction),
            "Test balanced accuracy": balanced_accuracy_score(y_test, prediction),
            "Fibroadenoma recall": recall_score(
                y_test, prediction, pos_label=1, zero_division=0
            ),
        },
    ])

    stats = X_train[KORLE_NUMERIC_FEATURES].agg(["min", "max", "median"]).T
    categories = {
        feature: sorted(X_train[feature].dropna().astype(str).unique().tolist())
        for feature in KORLE_CATEGORICAL_FEATURES
    }
    categorical_defaults = {}
    for feature in KORLE_CATEGORICAL_FEATURES:
        modes = X_train[feature].dropna().mode()
        categorical_defaults[feature] = modes.iloc[0] if len(modes) else None

    examples = {}
    for label, class_value in [(labels[0], 0), (labels[1], 1)]:
        group = X_train.loc[y_train == class_value]
        example = group[KORLE_NUMERIC_FEATURES].median().to_dict()
        for feature in KORLE_CATEGORICAL_FEATURES:
            modes = group[feature].dropna().mode()
            example[feature] = modes.iloc[0] if len(modes) else categorical_defaults[feature]
        examples[label] = example

    false_negatives = int(((y_test == 1) & (prediction == 0)).sum())
    return {
        "model": model,
        "features": KORLE_FEATURES.copy(),
        "numeric_features": KORLE_NUMERIC_FEATURES.copy(),
        "categorical_features": KORLE_CATEGORICAL_FEATURES.copy(),
        "cleaner": "korle",
        "categories": categories,
        "categorical_defaults": categorical_defaults,
        "kept_features": kept_features,
        "labels": labels,
        "scoring": "balanced accuracy",
        "best_config": f"{best_method} + {best_kernel} SVM",
        "best_params": best_search.best_params_,
        "comparison": comparison,
        "baseline_comparison": baseline_comparison,
        "stats": stats,
        "y_test": y_test.to_numpy(),
        "y_pred": prediction,
        "scores": scores,
        "metrics": {
            "Accuracy": accuracy_score(y_test, prediction),
            "Balanced accuracy": balanced_accuracy_score(y_test, prediction),
            "Fibroadenoma precision": precision_score(
                y_test, prediction, pos_label=1, zero_division=0
            ),
            "Fibroadenoma recall": recall_score(y_test, prediction, pos_label=1),
            "Fibroadenoma F1": f1_score(y_test, prediction, pos_label=1),
            "ROC AUC": roc_auc_score(y_test, scores),
            "Average precision": average_precision_score(y_test, scores),
            "False negatives": false_negatives,
        },
        "examples": examples,
        "class_counts": {
            labels[0]: int((y == 0).sum()),
            labels[1]: int((y == 1).sum()),
        },
        "train_size": len(X_train),
        "test_size": len(X_test),
        "n_records": len(X),
        "source": (
            "Gyan et al. (2019), Korle-Bu benign breast conditions dataset, "
            "Mendeley Data v1, https://doi.org/10.17632/893hg9bgg9.1 (CC BY 4.0)"
        ),
    }


def main():
    from ucimlrepo import fetch_ucirepo
    MODEL_DIR.mkdir(exist_ok=True)

    d = fetch_ucirepo(id=17)  # Wisconsin Diagnostic
    X = d.data.features.copy()
    y = d.data.targets.squeeze("columns").map({"B": 0, "M": 1}).astype("int64")
    joblib.dump(run_experiment(X, y, "recall", [5, 10, 20], ("Benign", "Malignant")),
                MODEL_DIR / "wisconsin.joblib")
    print("Saved Wisconsin model")

    d = fetch_ucirepo(id=451)  # Coimbra
    X = d.data.features.copy()
    y = d.data.targets.squeeze().map({1: 0, 2: 1}).astype("int64")
    joblib.dump(run_experiment(X, y, "balanced_accuracy", [3, 5, 7], ("Healthy control", "Patient")),
                MODEL_DIR / "coimbra.joblib")
    print("Saved Coimbra model")

    if not UCTH_CSV.exists():
        raise FileNotFoundError(
            f"UCTH CSV not found at {UCTH_CSV}. Restore the bundled dataset file."
        )
    ucth_data = pd.read_csv(UCTH_CSV, na_values=["#"])
    ucth_bundle = run_ucth_experiment(ucth_data)
    ucth_bundle["source"] = (
        "Eteng et al. (2023), UCTH Breast Cancer Dataset, Mendeley Data v2, "
        "https://doi.org/10.17632/63fpbc9cm4.2 (CC BY 4.0)"
    )
    joblib.dump(ucth_bundle, MODEL_DIR / "ucth.joblib")
    print("Saved UCTH Calabar model")

    if not KORLE_SAV.exists():
        raise FileNotFoundError(
            f"Korle Bu SPSS dataset not found at {KORLE_SAV}. Restore the bundled dataset file."
        )
    korle_data = pd.read_spss(KORLE_SAV, convert_categoricals=True)
    korle_bundle = run_korle_experiment(korle_data)
    joblib.dump(korle_bundle, MODEL_DIR / "korle.joblib")
    print("Saved Korle Bu benign-condition model")


if __name__ == "__main__":
    main()
