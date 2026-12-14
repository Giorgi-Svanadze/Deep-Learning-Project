import argparse
import json
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tcga.train import MODEL_CONFIGS
from tcga.config import INPUT_DIM, SEED
from tcga.data import load_tcga_data
from tcga.finetune import load_pretrained_model
from tcga.paths import PRETRAINING_DIR, EVALUATION_DIR
from tcga.representations import encode_raw

# Configuration
BRCA_CLASSES = [
    "BRCA.Basal",
    "BRCA.Her2",
    "BRCA.LumA",
    "BRCA.LumB",
    "BRCA.Normal",
]
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
MAX_CV_SPLITS = 3
MAX_ITER = 5000
OUTPUT_DIR = EVALUATION_DIR / "brca_subtype_probe"

# Dataset preparation and audit
def clean_subtype(series):
    """Normalize subtype strings and treat empty strings as missing."""
    result = series.astype("string").str.strip()
    return result.mask(result.eq(""))

def create_metadata_audit(metadata):
    """
    Save a compact audit of all BRCA-related annotations.
    This includes BRCA tumour subtypes and BRCA.Normal annotations.
    """
    audit_mask = (
        metadata["cancer_type"].eq("TCGA-BRCA")
        | metadata["subtype_clean"].str.startswith(
            "BRCA.",
            na=False,
        )
    )
    audit = metadata.loc[audit_mask].copy()
    counts = (
        audit.groupby(
            [
                "partition",
                "cancer_type",
                "sample_type",
                "subtype_clean",
            ],
            dropna=False,
        )
        .agg(
            samples=("sampleID", "count"),
            patients=("patient", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["partition", "cancer_type", "subtype_clean"],
            na_position="last",
        )
    )
    counts.to_csv(
        OUTPUT_DIR / "brca_metadata_audit.csv",
        index=False,
    )
    return counts

def select_brca_samples(metadata):
    """
    Select labelled BRCA tumour samples.
    BRCA.Normal is retained as a valid fifth subtype when
    the sample is classified as TCGA-BRCA tumour tissue.
    Normal-tissue samples are excluded using sample_type,
    not by filtering out the BRCA.Normal subtype.
    """
    metadata = metadata.copy()
    if "subtype" not in metadata.columns:
        raise ValueError(
            "Metadata has no 'subtype' column. "
            "Check prepare_data.py and metadata.csv."
        )
    metadata["subtype_clean"] = clean_subtype(
        metadata["subtype"]
    )
    tumour_mask = (
        metadata["cancer_type"].eq("TCGA-BRCA")
        & metadata["sample_type"].eq("Tumour")
    )
    labelled_mask = (
        tumour_mask
        & metadata["subtype_clean"].notna()
    )
    brca = metadata.loc[labelled_mask].copy()
    print(
        "Selected BRCA.Normal tumour samples:",
        int(brca["subtype_clean"].eq("BRCA.Normal").sum()),
    )
    observed_classes = sorted(
        brca["subtype_clean"].dropna().tolist()
    )
    unexpected = sorted(
        set(observed_classes) - set(BRCA_CLASSES)
    )
    missing = sorted(
        set(BRCA_CLASSES) - set(observed_classes)
    )
    if unexpected:
        raise ValueError(
            "Unexpected tumour BRCA subtypes found: "
            "{}".format(unexpected)
        )
    if missing:
        raise ValueError(
            "Expected BRCA subtypes are missing from the dataset: "
            "{}".format(missing)
        )

    # Keep a deterministic class ordering.
    class_names = list(BRCA_CLASSES)
    print("\nBRCA subtype audit")
    print("-" * 60)
    print("All TCGA-BRCA samples:",
          int(metadata["cancer_type"].eq("TCGA-BRCA").sum()))
    print("BRCA tumour samples with subtype:",
          len(brca))
    print("BRCA tumour samples with missing subtype:",
          int((tumour_mask & metadata["subtype_clean"].isna()).sum()))
    print(
        "BRCA.Normal annotations:",
        int(metadata["subtype_clean"].eq("BRCA.Normal").sum()),
    )
    print("\nSelected subtype counts:")
    print(
        brca.groupby("subtype_clean")
        .agg(
            samples=("sampleID", "count"),
            patients=("patient", "nunique"),
        )
        .reindex(class_names)
    )
    return brca, class_names, metadata

def prepare_partitions(X, metadata, brca, class_names):
    """Create the supervised fine-tuning and independent test subsets."""
    ft_indices = np.flatnonzero(
        (
            metadata["partition"].eq("finetune")
            & metadata.index.isin(brca.index)
        ).to_numpy()
    )
    test_indices = np.flatnonzero(
        (
            metadata["partition"].eq("test")
            & metadata.index.isin(brca.index)
        ).to_numpy()
    )
    if not len(ft_indices) or not len(test_indices):
        raise ValueError(
            "BRCA fine-tuning or test partition is empty."
        )
    metadata_ft = (
        metadata.iloc[ft_indices]
        .copy()
        .reset_index(drop=True)
    )
    metadata_test = (
        metadata.iloc[test_indices]
        .copy()
        .reset_index(drop=True)
    )

    # Explicit patient-level separation check.
    ft_patients = set(metadata_ft["patient"].astype(str))
    test_patients = set(metadata_test["patient"].astype(str))
    overlap = ft_patients & test_patients
    if overlap:
        raise ValueError(
            "Patient overlap between fine-tuning and test: "
            "{} patients.".format(len(overlap))
        )
    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }
    y_ft = (
        metadata_ft["subtype_clean"]
        .map(class_to_idx)
        .to_numpy(dtype=np.int64)
    )
    y_test = (
        metadata_test["subtype_clean"]
        .map(class_to_idx)
        .to_numpy(dtype=np.int64)
    )
    expected = set(range(len(class_names)))
    for name, labels in [
        ("fine-tuning", y_ft),
        ("test", y_test),
    ]:
        missing_classes = expected - set(np.unique(labels))
        if missing_classes:
            missing_names = [
                class_names[index]
                for index in sorted(missing_classes)
            ]
            raise ValueError(
                "{} partition is missing BRCA classes: {}".format(
                    name,
                    missing_names,
                )
            )
    X_ft = np.asarray(X[ft_indices], dtype=np.float32)
    X_test = np.asarray(X[test_indices], dtype=np.float32)
    if not np.isfinite(X_ft).all():
        raise FloatingPointError(
            "Non-finite fine-tuning expression values."
        )
    if not np.isfinite(X_test).all():
        raise FloatingPointError(
            "Non-finite test expression values."
        )
    return (
        X_ft,
        y_ft,
        metadata_ft,
        X_test,
        y_test,
        metadata_test,
    )

# Patient-level consistency and CV
def inspect_patient_subtypes(metadata_ft, metadata_test):
    """
    Report patients with multiple subtype annotations.
    Such patients remain grouped together during CV. We do not silently
    discard them, but save their records for inspection.
    """
    combined = pd.concat(
        [
            metadata_ft.assign(partition="finetune"),
            metadata_test.assign(partition="test"),
        ],
        ignore_index=True,
    )
    counts = (
        combined.groupby(["partition", "patient"])["subtype_clean"]
        .nunique()
    )
    inconsistent = counts[counts > 1]
    if len(inconsistent):
        keys = set(inconsistent.index.tolist())
        bad_mask = combined.apply(
            lambda row: (
                row["partition"],
                row["patient"],
            ) in keys,
            axis=1,
        )
        details = combined.loc[
            bad_mask,
            [
                "partition",
                "sampleID",
                "patient",
                "subtype_clean",
            ],
        ].sort_values(["partition", "patient"])
        details.to_csv(
            OUTPUT_DIR / "patients_with_multiple_subtypes.csv",
            index=False,
        )
        warnings.warn(
            "{} patients have multiple BRCA subtype labels. "
            "They remain grouped in CV, and their records were saved."
            .format(len(inconsistent))
        )
    else:
        print("No patients with conflicting BRCA subtype annotations.")
    return inconsistent

def create_cv_splits(y, groups, class_names, requested_splits=3):
    """
    Find the largest valid StratifiedGroupKFold configuration.
    Every training and validation fold must contain all five classes.
    Patients must never cross fold boundaries.
    """
    patient_counts = (
        pd.DataFrame({
            "label": y,
            "patient": groups,
        })
        .groupby("label")["patient"]
        .nunique()
    )
    minimum_patients = int(patient_counts.min())
    maximum_splits = min(
        requested_splits,
        minimum_patients,
    )
    expected_classes = set(range(len(class_names)))
    for n_splits in range(maximum_splits, 1, -1):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=SEED,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                splits = list(
                    splitter.split(
                        np.zeros(len(y)),
                        y,
                        groups,
                    )
                )
        except ValueError:
            continue
        valid = True
        for train_idx, val_idx in splits:
            train_groups = set(groups[train_idx])
            val_groups = set(groups[val_idx])
            if train_groups & val_groups:
                valid = False
                break
            if set(np.unique(y[train_idx])) != expected_classes:
                valid = False
                break
            if set(np.unique(y[val_idx])) != expected_classes:
                valid = False
                break
        if valid:
            print("\nUsing {} patient-grouped CV folds.".format(n_splits))
            for index, (train_idx, val_idx) in enumerate(
                splits,
                start=1,
            ):
                print(
                    "Fold {}: train={} samples, validation={} samples"
                    .format(index, len(train_idx), len(val_idx))
                )
            return splits
    raise ValueError(
        "Could not construct patient-grouped CV folds with all five "
        "BRCA classes represented in every validation fold. "
        "Distinct fine-tuning patients per class:\n{}".format(
            patient_counts.reindex(range(len(class_names))).to_string()
        )
    )

# REPRESENTATION EXTRACTION
def extract_latents(model, X, device, batch_size):
    """
    Extract deterministic representations from a selected expression
    matrix using the shared encode_raw() implementation.
    """
    model.eval()
    X_tensor = torch.from_numpy(
        np.asarray(X, dtype=np.float32)
    )
    batches = []
    with torch.no_grad():
        for start in range(0, len(X_tensor), batch_size):
            xb = X_tensor[
                start:start + batch_size
            ].to(device)
            z = encode_raw(model, xb)
            batches.append(
                z.detach().cpu().numpy()
            )
    if not batches:
        raise ValueError("Cannot extract latents from an empty dataset.")
    representations = np.concatenate(batches, axis=0)
    if representations.shape != (len(X), 32):
        raise RuntimeError(
            "Unexpected latent shape: {}".format(
                representations.shape
            )
        )
    if not np.isfinite(representations).all():
        raise FloatingPointError(
            "Non-finite latent representations."
        )
    return representations

def extract_all_representations(
    X_ft,
    X_test,
    batch_size,
    device,
):
    """Load each current checkpoint and extract both partitions."""
    latent_data = {}
    for model_key, model_config in MODEL_CONFIGS.items():
        checkpoint_path = (
            PRETRAINING_DIR
            / model_key
            / "best_model.pt"
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                "Missing pretrained checkpoint for '{}': {}".format(
                    model_key,
                    checkpoint_path,
                )
            )
        print("\n" + "=" * 65)
        print("Extracting:", model_key)
        print("=" * 65)
        model, checkpoint, loaded_config = load_pretrained_model(
            checkpoint_path=checkpoint_path,
            model_type=model_config["model_type"],
            input_dim=INPUT_DIM,
            device=device,
        )
        if loaded_config["flow_model"] != model_config["flow_model"]:
            raise ValueError(
                "Checkpoint flow configuration mismatch for {}."
                .format(model_key)
            )
        z_ft = extract_latents(
            model,
            X_ft,
            device,
            batch_size,
        )
        z_test = extract_latents(
            model,
            X_test,
            device,
            batch_size,
        )
        latent_data[model_key + "_finetune"] = z_ft
        latent_data[model_key + "_test"] = z_test
        print("Fine-tuning representation:", z_ft.shape)
        print("Test representation:", z_test.shape)
        del model
        del checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return latent_data

# CLASSIFIER EVALUATION
def evaluate_classifier(
    model_name,
    X_ft,
    y_ft,
    X_test,
    y_test,
    metadata_ft,
    metadata_test,
    class_names,
    cv_splits,
    use_scaler,
    n_jobs,
):
    """Tune and evaluate one logistic-regression classifier."""
    print("\n" + "=" * 70)
    print("CLASSIFIER:", model_name)
    print("=" * 70)
    steps = []
    if use_scaler:
        steps.append(
            ("scaler", StandardScaler())
        )
    steps.append(
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                solver="lbfgs",
                max_iter=MAX_ITER,
                random_state=SEED,
            ),
        )
    )
    pipeline = Pipeline(steps)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "classifier__C": C_VALUES,
        },
        scoring="balanced_accuracy",
        cv=cv_splits,
        refit=True,
        n_jobs=n_jobs,
        verbose=1,
        return_train_score=True,
        error_score="raise",
    )
    search.fit(X_ft, y_ft)
    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)
    labels = np.arange(len(class_names))
    accuracy = accuracy_score(y_test, y_pred)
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
    output_dir = OUTPUT_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Model and CV results.
    joblib.dump(
        best_model,
        output_dir / "model.joblib",
    )
    pd.DataFrame(search.cv_results_).to_csv(
        output_dir / "cv_results.csv",
        index=False,
    )

    # Confusion matrix and classification report.
    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report_text)
    pd.DataFrame(report_dict).T.to_csv(
        output_dir / "classification_report.csv"
    )

    # Prediction artifacts.
    prediction_frame = pd.DataFrame({
        "sampleID": metadata_test["sampleID"].astype(str),
        "patient": metadata_test["patient"].astype(str),
        "true_label": [
            class_names[index] for index in y_test
        ],
        "predicted_label": [
            class_names[index] for index in y_pred
        ],
    })
    prediction_frame.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=np.asarray(class_names, dtype=str),
        confusion_matrix=cm,
        sample_ids=metadata_test["sampleID"].astype(str).to_numpy(),
        patient_ids=metadata_test["patient"].astype(str).to_numpy(),
    )
    cv_std = float(
        search.cv_results_["std_test_score"][search.best_index_]
    )
    summary = {
        "model": model_name,
        "task": "BRCA_tumour_subtype",
        "class_names": class_names,
        "n_classes": len(class_names),
        "n_train_samples": int(len(y_ft)),
        "n_test_samples": int(len(y_test)),
        "n_train_patients": int(
            metadata_ft["patient"].nunique()
        ),
        "n_test_patients": int(
            metadata_test["patient"].nunique()
        ),
        "best_C": float(
            search.best_params_["classifier__C"]
        ),
        "best_cv_balanced_accuracy": float(
            search.best_score_
        ),
        "cv_balanced_accuracy_std": cv_std,
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(balanced_accuracy),
        "test_macro_f1": float(macro_f1),
        "confusion_matrix": cm.tolist(),
        "best_params": search.best_params_,
    }
    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)
    print("\nBest parameters:", search.best_params_)
    print("CV balanced accuracy: {:.4f} +/- {:.4f}".format(
        search.best_score_,
        cv_std,
    ))
    print("Test accuracy:          {:.4f}".format(accuracy))
    print("Test balanced accuracy: {:.4f}".format(balanced_accuracy))
    print("Test macro-F1:          {:.4f}".format(macro_f1))
    return summary

# MAIN
def main():
    parser = argparse.ArgumentParser(
        description="BRCA tumour subtype representation probe."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=MAX_CV_SPLITS,
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if args.n_splits < 2:
        raise ValueError("--n-splits must be at least 2.")
    if args.n_jobs < 1:
        raise ValueError("--n-jobs must be at least 1.")
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    print("Output:", OUTPUT_DIR)

    # Load processed data and metadata
    X, metadata = load_tcga_data()
    metadata = metadata.copy()
    metadata["subtype_clean"] = clean_subtype(
        metadata["subtype"]
    )
    print("\nDataset shape:", X.shape)

    # Audit subtype data
    audit = create_metadata_audit(metadata)
    print("\nSaved BRCA metadata audit:")
    print(audit.to_string(index=False))
    brca, class_names, metadata = select_brca_samples(
        metadata
    )

    # Prepare the two supervised partitions
    (
        X_ft,
        y_ft,
        metadata_ft,
        X_test,
        y_test,
        metadata_test,
    ) = prepare_partitions(
        X,
        metadata,
        brca,
        class_names,
    )
    metadata_ft.to_csv(
        OUTPUT_DIR / "metadata_finetune.csv",
        index=False,
    )
    metadata_test.to_csv(
        OUTPUT_DIR / "metadata_test.csv",
        index=False,
    )
    print("\nFine-tuning samples:", len(y_ft))
    print("Fine-tuning patients:", metadata_ft["patient"].nunique())
    print("Test samples:", len(y_test))
    print("Test patients:", metadata_test["patient"].nunique())

    # Class counts by partition.
    class_counts = []
    for partition_name, frame in [
        ("finetune", metadata_ft),
        ("test", metadata_test),
    ]:
        counts = (
            frame.groupby("subtype_clean")
            .agg(
                samples=("sampleID", "count"),
                patients=("patient", "nunique"),
            )
            .reindex(class_names)
            .reset_index()
        )
        counts.insert(0, "partition", partition_name)
        class_counts.append(counts)
    class_counts = pd.concat(
        class_counts,
        ignore_index=True,
    )
    class_counts.to_csv(
        OUTPUT_DIR / "class_counts.csv",
        index=False,
    )
    print("\nBRCA partition counts:")
    print(class_counts.to_string(index=False))

    # Patient subtype consistency.
    inspect_patient_subtypes(
        metadata_ft,
        metadata_test,
    )
    groups_ft = metadata_ft["patient"].astype(str).to_numpy()

    # Generate identical CV folds for every representation
    cv_splits = create_cv_splits(
        y_ft,
        groups_ft,
        class_names,
        requested_splits=args.n_splits,
    )

    # Raw expression baseline
    results = []
    raw_result = evaluate_classifier(
        model_name="raw_expression",
        X_ft=X_ft,
        y_ft=y_ft,
        X_test=X_test,
        y_test=y_test,
        metadata_ft=metadata_ft,
        metadata_test=metadata_test,
        class_names=class_names,
        cv_splits=cv_splits,
        use_scaler=False,
        n_jobs=args.n_jobs,
    )
    results.append(raw_result)

    # Extract the four pretrained representations
    latent_data = extract_all_representations(
        X_ft=X_ft,
        X_test=X_test,
        batch_size=args.batch_size,
        device=device,
    )

    # Save the compact representation archive.
    archive = {
        "class_names": np.asarray(class_names, dtype=str),
        "sample_ids_finetune": metadata_ft["sampleID"].astype(str).to_numpy(),
        "sample_ids_test": metadata_test["sampleID"].astype(str).to_numpy(),
        "patient_ids_finetune": metadata_ft["patient"].astype(str).to_numpy(),
        "patient_ids_test": metadata_test["patient"].astype(str).to_numpy(),
    }
    archive.update(latent_data)
    np.savez_compressed(
        OUTPUT_DIR / "latent_representations.npz",
        **archive,
    )

    # Evaluate each representation
    for model_key in MODEL_CONFIGS:
        z_ft = latent_data[model_key + "_finetune"]
        z_test = latent_data[model_key + "_test"]
        result = evaluate_classifier(
            model_name=model_key,
            X_ft=z_ft,
            y_ft=y_ft,
            X_test=z_test,
            y_test=y_test,
            metadata_ft=metadata_ft,
            metadata_test=metadata_test,
            class_names=class_names,
            cv_splits=cv_splits,
            use_scaler=True,
            n_jobs=args.n_jobs,
        )
        results.append(result)

    # Global comparison
    summary = pd.DataFrame([
        {
            "model": item["model"],
            "best_C": item["best_C"],
            "cv_balanced_accuracy": item["best_cv_balanced_accuracy"],
            "cv_balanced_accuracy_std": item["cv_balanced_accuracy_std"],
            "test_accuracy": item["test_accuracy"],
            "test_balanced_accuracy": item["test_balanced_accuracy"],
            "test_macro_f1": item["test_macro_f1"],
        }
        for item in results
    ])
    summary.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )
    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)
    print("\n" + "=" * 70)
    print("BRCA SUBTYPE PROBE COMPLETED")
    print("=" * 70)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()