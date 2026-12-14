import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from tcga.config import N_CLASSES, SEED
from tcga.paths import (
    X_PATH,
    METADATA_PATH,
    baseline_run_dir,
)


# ============================================================
# CONFIGURATION
# ============================================================

C_VALUES = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
]

PCA_COMPONENTS = [
    100,
    300,
    500,
]

MAX_ITER = 5000
MAX_CV_SPLITS = 5


# ============================================================
# UTILITIES
# ============================================================

def json_default(value):
    """Convert NumPy values and paths to JSON-compatible values."""

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.bool_):
        return bool(value)

    raise TypeError(
        "Cannot serialize {}".format(type(value))
    )


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    """
    Load the preprocessed expression matrix and metadata.

    X has already been standardized by preprocessing.
    Its scaler was fitted exclusively on the pretraining partition.

    Therefore, do not fit another StandardScaler here.
    """

    if not X_PATH.exists():
        raise FileNotFoundError(X_PATH)

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    print("Loading TCGA data...")

    X = np.load(
        X_PATH,
        mmap_mode="r",
    )

    metadata = pd.read_csv(
        METADATA_PATH
    )

    required_columns = {
        "sampleID",
        "patient",
        "cancer_type",
        "partition",
    }

    missing = required_columns - set(metadata.columns)

    if missing:
        raise ValueError(
            "Metadata is missing required columns: {}".format(
                sorted(missing)
            )
        )

    if X.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional expression matrix, got {}.".format(
                X.shape
            )
        )

    if len(X) != len(metadata):
        raise ValueError(
            "Feature/metadata length mismatch: {} vs {}.".format(
                len(X),
                len(metadata),
            )
        )

    for column in [
        "sampleID",
        "patient",
        "cancer_type",
        "partition",
    ]:

        if metadata[column].isna().any():
            raise ValueError(
                "Missing values in metadata column '{}'.".format(
                    column
                )
            )

    if metadata["sampleID"].duplicated().any():
        raise ValueError(
            "Duplicate sampleID values found."
        )

    print("Expression matrix:", X.shape)
    print("Metadata:", metadata.shape)

    return X, metadata


# ============================================================
# PARTITIONS AND CLASS ENCODING
# ============================================================

def prepare_partitions(X, metadata):
    """
    Create fine-tuning and test partitions.

    Use a shared alphabetically sorted class ordering, matching
    the supervised fine-tuning pipeline.
    """

    train_mask = (
        metadata["partition"] == "finetune"
    ).to_numpy()

    test_mask = (
        metadata["partition"] == "test"
    ).to_numpy()

    train_metadata = (
        metadata.loc[train_mask]
        .reset_index(drop=True)
    )

    test_metadata = (
        metadata.loc[test_mask]
        .reset_index(drop=True)
    )

    if len(train_metadata) == 0 or len(test_metadata) == 0:
        raise ValueError(
            "Fine-tuning or test partition is empty."
        )

    # --------------------------------------------------------
    # Patient independence
    # --------------------------------------------------------

    train_patients = set(
        train_metadata["patient"].astype(str)
    )

    test_patients = set(
        test_metadata["patient"].astype(str)
    )

    overlap = train_patients & test_patients

    if overlap:
        raise ValueError(
            "Patient leakage between fine-tuning and test: "
            "{} overlapping patients.".format(len(overlap))
        )

    # --------------------------------------------------------
    # Shared class encoding
    # --------------------------------------------------------

    class_names = sorted(
        metadata.loc[
            metadata["partition"].isin(["finetune", "test"]),
            "cancer_type",
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    if len(class_names) != N_CLASSES:
        raise ValueError(
            "Expected {} cancer types, found {}: {}".format(
                N_CLASSES,
                len(class_names),
                class_names,
            )
        )

    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(class_names)
    }

    y_train = (
        train_metadata["cancer_type"]
        .astype(str)
        .map(class_to_idx)
        .to_numpy(dtype=np.int64)
    )

    y_test = (
        test_metadata["cancer_type"]
        .astype(str)
        .map(class_to_idx)
        .to_numpy(dtype=np.int64)
    )

    expected_classes = set(range(N_CLASSES))

    if set(np.unique(y_train)) != expected_classes:
        raise ValueError(
            "Fine-tuning partition does not contain all classes."
        )

    if set(np.unique(y_test)) != expected_classes:
        raise ValueError(
            "Test partition does not contain all classes."
        )

    # --------------------------------------------------------
    # Expression arrays
    # --------------------------------------------------------

    X_train = np.asarray(
        X[train_mask],
        dtype=np.float32,
    )

    X_test = np.asarray(
        X[test_mask],
        dtype=np.float32,
    )

    if not np.isfinite(X_train).all():
        raise ValueError(
            "Non-finite values in fine-tuning features."
        )

    if not np.isfinite(X_test).all():
        raise ValueError(
            "Non-finite values in test features."
        )

    return (
        X_train,
        y_train,
        train_metadata,
        X_test,
        y_test,
        test_metadata,
        class_names,
    )

def restrict_to_split(
    X_train,
    y_train,
    train_metadata,
    split_file,
):
    """
    Restrict baseline training to the exact samples used
    to train the supervised VAE classifiers.

    The validation samples are excluded.
    """

    split_file = Path(
        split_file
    ).expanduser().resolve()

    if not split_file.exists():
        raise FileNotFoundError(split_file)

    with np.load(
        split_file,
        allow_pickle=True,
    ) as split:

        if "train_sample_ids" not in split.files:
            raise ValueError(
                "Split file does not contain train_sample_ids."
            )

        wanted_ids = (
            split["train_sample_ids"]
            .astype(str)
            .reshape(-1)
        )

    if len(wanted_ids) == 0:
        raise ValueError(
            "Supervised training split is empty."
        )

    if len(np.unique(wanted_ids)) != len(wanted_ids):
        raise ValueError(
            "Duplicate IDs in supervised training split."
        )

    sample_ids = (
        train_metadata["sampleID"]
        .astype(str)
    )

    if sample_ids.duplicated().any():
        raise ValueError(
            "Duplicate sample IDs in fine-tuning metadata."
        )

    keep = sample_ids.isin(
        set(wanted_ids)
    ).to_numpy()

    observed_ids = set(sample_ids[keep])
    missing_ids = set(wanted_ids) - observed_ids

    if missing_ids:
        raise ValueError(
            "Split file contains {} IDs absent from "
            "the fine-tuning partition.".format(
                len(missing_ids)
            )
        )

    if set(np.unique(y_train[keep])) != set(range(N_CLASSES)):
        raise ValueError(
            "Training subset is missing one or more classes."
        )

    X_selected = np.asarray(
        X_train[keep],
        dtype=np.float32,
    )

    y_selected = y_train[keep]

    metadata_selected = (
        train_metadata.loc[keep]
        .reset_index(drop=True)
    )

    print("\nRestricted baseline training split")
    print("-" * 50)
    print("Samples:", len(y_selected))
    print(
        "Patients:",
        metadata_selected["patient"].nunique(),
    )

    return (
        X_selected,
        y_selected,
        metadata_selected,
    )


# ============================================================
# CROSS-VALIDATION
# ============================================================

def create_cv_splits(y, groups, seed):
    """
    Create patient-grouped stratified CV splits.

    The number of folds is limited by the number of distinct
    patients available for the least-represented class.
    """

    temporary = pd.DataFrame({
        "label": y,
        "patient": groups,
    })

    patients_per_class = (
        temporary.groupby("label")["patient"]
        .nunique()
    )

    minimum_patients = int(
        patients_per_class.min()
    )

    n_splits = min(
        MAX_CV_SPLITS,
        minimum_patients,
    )

    if n_splits < 2:
        raise ValueError(
            "Not enough distinct patients per class for grouped CV."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    splits = list(
        splitter.split(
            np.zeros(len(y)),
            y,
            groups,
        )
    )

    # --------------------------------------------------------
    # Defensive verification
    # --------------------------------------------------------

    expected_classes = set(
        range(N_CLASSES)
    )

    for fold, (train_idx, validation_idx) in enumerate(
        splits,
        start=1,
    ):

        train_groups = set(
            groups[train_idx]
        )

        validation_groups = set(
            groups[validation_idx]
        )

        if train_groups & validation_groups:
            raise RuntimeError(
                "Patient leakage detected in CV fold {}.".format(
                    fold
                )
            )

        if set(np.unique(y[train_idx])) != expected_classes:
            raise RuntimeError(
                "CV fold {} training split is missing a class.".format(
                    fold
                )
            )

    return splits


def fixed_macro_recall(
    y_true,
    y_pred,
    labels,
):
    """
    Macro recall over all configured classes.

    This keeps the CV scoring definition fixed even if a validation
    fold contains no samples from a rare class.
    """

    return recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


# ============================================================
# PIPELINE
# ============================================================

def create_pipeline(
    use_pca,
    seed,
):
    """Create raw logistic regression or PCA + logistic regression."""

    steps = []

    if use_pca:

        steps.append((
            "pca",
            PCA(
                svd_solver="randomized",
                iterated_power=3,
                random_state=seed,
            ),
        ))

    steps.append((
        "classifier",
        LogisticRegression(
            penalty="l2",
            solver="lbfgs",
            class_weight="balanced",
            max_iter=MAX_ITER,
            random_state=seed,
        ),
    ))

    return Pipeline(steps)


# ============================================================
# ONE BASELINE EXPERIMENT
# ============================================================

def run_experiment(
    X_train,
    y_train,
    train_metadata,
    X_test,
    y_test,
    test_metadata,
    class_names,
    variant,
    seed,
    n_jobs=1,
):
    """
    Tune, train, evaluate and save one baseline.

    variant:
        raw -> raw expression + logistic regression
        pca -> PCA + logistic regression
    """

    if variant not in {"raw", "pca"}:
        raise ValueError(
            "Unknown experiment variant: {}".format(variant)
        )

    use_pca = variant == "pca"

    run_root = baseline_run_dir(
        "cancer_type",
        seed,
    )

    output_dir = run_root / (
        "raw_logistic" if variant == "raw"
        else "pca_logistic"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    groups = (
        train_metadata["patient"]
        .astype(str)
        .to_numpy()
    )

    cv_splits = create_cv_splits(
        y_train,
        groups,
        seed,
    )

    pipeline = create_pipeline(
        use_pca=use_pca,
        seed=seed,
    )

    # --------------------------------------------------------
    # Parameter grid
    # --------------------------------------------------------

    param_grid = {
        "classifier__C": C_VALUES,
    }

    if use_pca:

        smallest_fold = min(
            len(train_idx)
            for train_idx, _ in cv_splits
        )

        valid_components = [
            component
            for component in PCA_COMPONENTS
            if component <= min(
                smallest_fold,
                X_train.shape[1],
            )
        ]

        if not valid_components:
            raise ValueError(
                "No valid PCA component counts for this dataset."
            )

        param_grid["pca__n_components"] = valid_components

    # --------------------------------------------------------
    # Scoring
    # --------------------------------------------------------

    scorer = make_scorer(
        fixed_macro_recall,
        labels=np.arange(len(class_names)),
    )

    print("\n" + "=" * 75)
    print("EXPERIMENT:", variant)
    print("=" * 75)

    print("Training samples:", len(y_train))
    print("Test samples:", len(y_test))
    print("Features:", X_train.shape[1])
    print("Training patients:", train_metadata["patient"].nunique())
    print("CV folds:", len(cv_splits))
    print("Parameter grid:", param_grid)

    # --------------------------------------------------------
    # Grid search
    # --------------------------------------------------------

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scorer,
        cv=cv_splits,
        refit=True,
        n_jobs=n_jobs,
        pre_dispatch=n_jobs,
        verbose=1,
        return_train_score=True,
        error_score="raise",
    )

    # Only the fine-tuning partition is used for model selection.
    search.fit(
        X_train,
        y_train,
    )

    best_model = search.best_estimator_

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)

    labels = np.arange(
        len(class_names)
    )

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        y_pred,
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels,
    )

    report_text = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    joblib.dump(
        best_model,
        output_dir / "best_model.joblib",
    )

    # --------------------------------------------------------
    # Save CV results
    # --------------------------------------------------------

    pd.DataFrame(
        search.cv_results_
    ).to_csv(
        output_dir / "cv_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save confusion matrix and classification report
    # --------------------------------------------------------

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    pd.DataFrame(
        report_dict
    ).T.to_csv(
        output_dir / "classification_report.csv"
    )

    (
        output_dir / "classification_report.txt"
    ).write_text(
        report_text,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    np.savez_compressed(
        output_dir / "test_predictions.npz",
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=np.asarray(
            class_names,
            dtype=str,
        ),
        confusion_matrix=cm,
        sample_ids=(
            test_metadata["sampleID"]
            .astype(str)
            .to_numpy()
        ),
        patient_ids=(
            test_metadata["patient"]
            .astype(str)
            .to_numpy()
        ),
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary = {
        "experiment": variant,
        "task": "cancer_type",
        "seed": int(seed),
        "n_classes": len(class_names),
        "class_names": class_names,
        "n_train_samples": len(y_train),
        "n_test_samples": len(y_test),
        "n_train_patients": int(
            train_metadata["patient"].nunique()
        ),
        "n_test_patients": int(
            test_metadata["patient"].nunique()
        ),
        "n_features": int(X_train.shape[1]),
        "n_cv_folds": len(cv_splits),
        "cv_scoring": "macro_recall_fixed_19_classes",
        "best_params": search.best_params_,
        "best_cv_macro_recall": float(search.best_score_),
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(balanced_accuracy),
        "test_macro_f1": float(macro_f1),
        "output_dir": str(output_dir),
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            default=json_default,
        )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print("\nBest parameters:", search.best_params_)

    print(
        "Best CV macro recall: {:.4f}".format(
            search.best_score_
        )
    )

    print("Test accuracy:          {:.4f}".format(accuracy))
    print("Test balanced accuracy: {:.4f}".format(balanced_accuracy))
    print("Test macro-F1:          {:.4f}".format(macro_f1))

    print("\nSaved to:", output_dir)

    return summary


# ============================================================
# MAIN
# ============================================================

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Multiclass logistic regression baselines for TCGA."
    )

    parser.add_argument(
        "--model",
        choices=["raw", "pca", "both"],
        default="both",
        help="Which experiment to run.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="GridSearchCV parallel jobs. Keep at 1 to limit memory use.",
    )

    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Supervised VAE training split archive.",
    )

    args = parser.parse_args(argv)

    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1.")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    X, metadata = load_data()

    (
        X_train,
        y_train,
        train_metadata,
        X_test,
        y_test,
        test_metadata,
        class_names,
    ) = prepare_partitions(
        X,
        metadata,
    )

    if args.split_file is not None:
        (
            X_train,
            y_train,
            train_metadata,
        ) = restrict_to_split(
            X_train,
            y_train,
            train_metadata,
            args.split_file,
        )

    print("\nDataset:", X.shape)
    print("Fine-tuning partition:", X_train.shape)
    print("Test partition:", X_test.shape)
    print("Cancer types:", len(class_names))

    # --------------------------------------------------------
    # Run selected experiments
    # --------------------------------------------------------

    variants = (
        ["raw", "pca"]
        if args.model == "both"
        else [args.model]
    )

    summaries = []

    for variant in variants:

        summary = run_experiment(
            X_train=X_train,
            y_train=y_train,
            train_metadata=train_metadata,
            X_test=X_test,
            y_test=y_test,
            test_metadata=test_metadata,
            class_names=class_names,
            variant=variant,
            seed=args.seed,
            n_jobs=args.n_jobs,
        )

        summaries.append(summary)

    # --------------------------------------------------------
    # Combined comparison
    # --------------------------------------------------------

    comparison = pd.DataFrame([
        {
            "experiment": item["experiment"],
            "best_cv_macro_recall": item["best_cv_macro_recall"],
            "test_accuracy": item["test_accuracy"],
            "test_balanced_accuracy": item["test_balanced_accuracy"],
            "test_macro_f1": item["test_macro_f1"],
            "best_params": str(item["best_params"]),
        }
        for item in summaries
    ])

    comparison_dir = baseline_run_dir(
        "cancer_type",
        args.seed,
    )

    comparison_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        comparison_dir / "logistic_regression_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("BASELINE COMPARISON")
    print("=" * 75)

    print(
        comparison.to_string(index=False)
    )


if __name__ == "__main__":
    main()