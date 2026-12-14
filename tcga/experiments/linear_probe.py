import argparse
import json
import warnings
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
from tcga.config import INPUT_DIM, LATENT_DIM, N_CLASSES, SEED
from tcga.data import load_tcga_data
from tcga.finetune import load_pretrained_model
from tcga.paths import PRETRAINING_DIR, EVALUATION_DIR
from tcga.representations import encode_raw


# CONFIGURATION
MODEL_SPECS = {
    "euclidean_vae": {
        "model_type": "euclidean",
        "flow_model": None,
    },
    "euclidean_realnvp": {
        "model_type": "euclidean",
        "flow_model": "RealNVP",
    },
    "hyperbolic_vae": {
        "model_type": "hyperbolic",
        "flow_model": None,
    },
    "hyperbolic_tangentrealnvp": {
        "model_type": "hyperbolic",
        "flow_model": "TangentRealNVP",
    },
}
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
MAX_CV_SPLITS = 5
MAX_ITER = 5000
OUTPUT_DIR = EVALUATION_DIR / "linear_probe"

# DATA PREPARATION
def load_data():
    """
    Load the processed expression matrix and metadata.
    The expression matrix is used only for representation extraction.
    Classification itself happens in the 32-dimensional latent space.
    """
    print("Loading TCGA dataset...")
    X, metadata = load_tcga_data()
    required_columns = {
        "sampleID",
        "patient",
        "cancer_type",
        "partition",
    }
    missing = required_columns - set(metadata.columns)
    if missing:
        raise ValueError(
            "Missing metadata columns: {}".format(sorted(missing))
        )
    if metadata["sampleID"].duplicated().any():
        raise ValueError("Duplicate sample IDs found.")
    if metadata["patient"].isna().any():
        raise ValueError("Missing patient IDs found.")
    if metadata["cancer_type"].isna().any():
        raise ValueError("Missing cancer type labels found.")
    if len(X) != len(metadata):
        raise ValueError(
            "Expression/metadata length mismatch: {} vs {}".format(
                len(X),
                len(metadata),
            )
        )

    # Select fixed partitions
    ft_mask = metadata["partition"].eq("finetune").to_numpy()
    test_mask = metadata["partition"].eq("test").to_numpy()
    metadata_ft = (
        metadata.loc[ft_mask]
        .copy()
        .reset_index(drop=True)
    )
    metadata_test = (
        metadata.loc[test_mask]
        .copy()
        .reset_index(drop=True)
    )
    ft_indices = np.flatnonzero(ft_mask)
    test_indices = np.flatnonzero(test_mask)
    if len(metadata_ft) == 0 or len(metadata_test) == 0:
        raise ValueError("Fine-tuning or test partition is empty.")

    # Verify patient-level separation
    ft_patients = set(
        metadata_ft["patient"].astype(str)
    )
    test_patients = set(
        metadata_test["patient"].astype(str)
    )
    overlap = ft_patients & test_patients
    if overlap:
        raise ValueError(
            "Patient overlap between fine-tuning and test: {}".format(
                len(overlap)
            )
        )

    # Prepare the 19-class target
    class_names = sorted(
        metadata_ft["cancer_type"].astype(str).unique().tolist()
    )
    if len(class_names) != N_CLASSES:
        raise ValueError(
            "Expected {} classes, found {}: {}".format(
                N_CLASSES,
                len(class_names),
                class_names,
            )
        )
    test_classes = set(
        metadata_test["cancer_type"].astype(str).unique()
    )
    unknown_test_classes = test_classes - set(class_names)
    missing_test_classes = set(class_names) - test_classes
    if unknown_test_classes or missing_test_classes:
        raise ValueError(
            "Fine-tuning/test class mismatch.\n"
            "Unknown test classes: {}\n"
            "Missing test classes: {}".format(
                sorted(unknown_test_classes),
                sorted(missing_test_classes),
            )
        )
    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }
    y_ft = (
        metadata_ft["cancer_type"]
        .astype(str)
        .map(class_to_idx)
        .to_numpy(dtype=np.int64)
    )
    y_test = (
        metadata_test["cancer_type"]
        .astype(str)
        .map(class_to_idx)
        .to_numpy(dtype=np.int64)
    )
    print("Expression matrix:", X.shape)
    print("Fine-tuning samples:", len(metadata_ft))
    print("Fine-tuning patients:", len(ft_patients))
    print("Test samples:", len(metadata_test))
    print("Test patients:", len(test_patients))
    print("Patient overlap:", len(overlap))
    print("Cancer classes:", len(class_names))
    print("\nFine-tuning class distribution:")
    print(metadata_ft["cancer_type"].value_counts().sort_index())
    print("\nTest class distribution:")
    print(metadata_test["cancer_type"].value_counts().sort_index())
    return (
        X,
        ft_indices,
        test_indices,
        metadata_ft,
        metadata_test,
        y_ft,
        y_test,
        class_names,
    )

# PATIENT-GROUPED CROSS-VALIDATION
def create_cv_splits(y, groups, class_names, requested_splits=5):
    """
    Create reproducible patient-grouped stratified CV splits.
    All 19 classes must occur in every train and validation fold.
    If five folds are not feasible, try fewer folds.
    """
    class_patient_counts = (
        pd.DataFrame({
            "label": y,
            "patient": groups,
        })
        .groupby("label")["patient"]
        .nunique()
    )
    minimum_patients = int(class_patient_counts.min())
    maximum_splits = min(
        requested_splits,
        MAX_CV_SPLITS,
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
            train_patients = set(groups[train_idx])
            val_patients = set(groups[val_idx])
            if train_patients & val_patients:
                valid = False
                break
            if set(np.unique(y[train_idx])) != expected_classes:
                valid = False
                break
            if set(np.unique(y[val_idx])) != expected_classes:
                valid = False
                break
        if valid:
            print("\nUsing {} grouped CV folds.".format(n_splits))
            for fold, (train_idx, val_idx) in enumerate(
                splits,
                start=1,
            ):
                print(
                    "Fold {}: train={} samples, validation={} samples, "
                    "train patients={}, validation patients={}".format(
                        fold,
                        len(train_idx),
                        len(val_idx),
                        len(set(groups[train_idx])),
                        len(set(groups[val_idx])),
                    )
                )
            return splits
    raise ValueError(
        "Could not construct valid patient-grouped CV folds "
        "containing all classes in every validation fold.\n"
        "Distinct patients per class:\n{}".format(
            class_patient_counts.to_string()
        )
    )

def save_cv_fold_manifest(
    cv_splits,
    metadata_ft,
):
    """Save the exact sample-to-fold assignment for reproducibility."""
    records = []
    for fold, (_, val_idx) in enumerate(cv_splits, start=1):
        for index in val_idx:
            row = metadata_ft.iloc[index]
            records.append({
                "sampleID": str(row["sampleID"]),
                "patient": str(row["patient"]),
                "cancer_type": str(row["cancer_type"]),
                "validation_fold": fold,
            })
    frame = pd.DataFrame(records)
    if frame["sampleID"].duplicated().any():
        raise RuntimeError(
            "A sample occurs in more than one validation fold."
        )
    if len(frame) != len(metadata_ft):
        raise RuntimeError(
            "Some fine-tuning samples are missing from CV folds."
        )
    frame.to_csv(
        OUTPUT_DIR / "cv_fold_manifest.csv",
        index=False,
    )

# REPRESENTATION EXTRACTION
def extract_partition(
    model,
    X,
    indices,
    device,
    batch_size,
):
    """
    Extract deterministic latent representations for selected rows.
    Indexing is performed in batches to avoid creating an additional
    large copy of the complete expression partition.
    """
    model.eval()

    # Synchronize the hyperbolic flow with the VAE radius.
    if (
        getattr(model, "type", None) == "hyperbolic"
        and model.flow_model is not None
    ):
        model.flow_model.radius = model.radius
    batches = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            xb = torch.as_tensor(
                np.asarray(X[batch_indices], dtype=np.float32),
                device=device,
            )
            z = encode_raw(model, xb)
            batches.append(
                z.detach().cpu().numpy()
            )
    if not batches:
        raise ValueError("Cannot extract an empty partition.")
    result = np.concatenate(batches, axis=0)
    expected_shape = (
        len(indices),
        LATENT_DIM,
    )
    if result.shape != expected_shape:
        raise RuntimeError(
            "Unexpected representation shape: {} != {}".format(
                result.shape,
                expected_shape,
            )
        )
    if not np.isfinite(result).all():
        raise FloatingPointError(
            "Non-finite latent representations detected."
        )
    return result

def extract_all_representations(
    X,
    ft_indices,
    test_indices,
    batch_size,
    device,
    selected_models=None,
):
    """
    Extract fine-tuning and test embeddings for selected pretrained VAEs.
    Checkpoints are loaded sequentially to limit memory use.
    """
    if selected_models is None:
        selected_models = list(MODEL_SPECS.keys())
    all_latents = {}
    manifest = []
    for model_key in selected_models:
        if model_key not in MODEL_SPECS:
            raise ValueError(
                "Unknown model key: {}".format(model_key)
            )
        spec = MODEL_SPECS[model_key]
        checkpoint_path = (
            PRETRAINING_DIR
            / model_key
            / "best_model.pt"
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                "Pretrained checkpoint not found: {}".format(
                    checkpoint_path
                )
            )
        print("\n" + "=" * 70)
        print("EXTRACTING:", model_key)
        print("=" * 70)
        model, checkpoint, loaded_config = load_pretrained_model(
            checkpoint_path=checkpoint_path,
            model_type=spec["model_type"],
            input_dim=INPUT_DIM,
            device=device,
        )
        if loaded_config.get("flow_model") != spec["flow_model"]:
            raise ValueError(
                "Checkpoint flow mismatch for {}. "
                "Expected {}, found {}.".format(
                    model_key,
                    spec["flow_model"],
                    loaded_config.get("flow_model"),
                )
            )
        z_ft = extract_partition(
            model,
            X,
            ft_indices,
            device,
            batch_size,
        )
        z_test = extract_partition(
            model,
            X,
            test_indices,
            device,
            batch_size,
        )
        all_latents[model_key + "_finetune"] = z_ft
        all_latents[model_key + "_test"] = z_test
        radius = None
        if spec["model_type"] == "hyperbolic":
            radius = float(
                model.radius.detach().cpu().item()
            )
        manifest.append({
            "model": model_key,
            "checkpoint": str(checkpoint_path),
            "epoch": checkpoint.get("epoch"),
            "best_val_loss": checkpoint.get("best_val_loss"),
            "latent_dim": LATENT_DIM,
            "radius": radius,
            "n_finetune_samples": len(z_ft),
            "n_test_samples": len(z_test),
        })
        print("Fine-tuning:", z_ft.shape)
        print("Test:", z_test.shape)
        del model
        del checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return all_latents, manifest

# LINEAR PROBE
def run_linear_probe(
    model_name,
    Z_ft,
    Z_test,
    y_ft,
    y_test,
    metadata_ft,
    metadata_test,
    class_names,
    cv_splits,
    n_jobs,
):
    """
    Train and evaluate a logistic regression linear probe.
    The VAE encoder remains completely frozen. StandardScaler is fitted
    inside each CV training fold, avoiding validation leakage.
    """
    print("\n" + "=" * 70)
    print("LINEAR PROBE:", model_name)
    print("=" * 70)
    if len(Z_ft) != len(y_ft):
        raise ValueError(
            "Fine-tuning representation/label mismatch."
        )
    if len(Z_test) != len(y_test):
        raise ValueError(
            "Test representation/label mismatch."
        )
    print("Fine-tuning embedding:", Z_ft.shape)
    print("Test embedding:", Z_test.shape)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                solver="lbfgs",
                max_iter=MAX_ITER,
                random_state=SEED,
            ),
        ),
    ])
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
    print("\nRunning patient-grouped cross-validation...")
    search.fit(
        Z_ft,
        y_ft,
    )
    best_model = search.best_estimator_
    print("\nBest parameters:", search.best_params_)
    print(
        "Best CV balanced accuracy: {:.4f}".format(
            search.best_score_
        )
    )

    # Independent test evaluation
    y_pred = best_model.predict(Z_test)
    y_prob = best_model.predict_proba(Z_test)
    labels = np.arange(len(class_names))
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
    matrix = confusion_matrix(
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
    cv_std = float(
        search.cv_results_["std_test_score"][search.best_index_]
    )
    print("\nTEST RESULTS")
    print("-" * 50)
    print("Accuracy:          {:.4f}".format(accuracy))
    print("Balanced accuracy: {:.4f}".format(balanced_accuracy))
    print("Macro F1:          {:.4f}".format(macro_f1))
    print(
        "CV balanced accuracy: {:.4f} +/- {:.4f}".format(
            search.best_score_,
            cv_std,
        )
    )
    print("\nConfusion matrix:")
    print(matrix)
    print("\nClassification report:")
    print(report_text)

    # Save outputs
    output_dir = OUTPUT_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        best_model,
        output_dir / "model.joblib",
    )
    pd.DataFrame(search.cv_results_).to_csv(
        output_dir / "cv_results.csv",
        index=False,
    )
    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    pd.DataFrame(report_dict).T.to_csv(
        output_dir / "classification_report.csv"
    )
    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report_text)
    prediction_frame = pd.DataFrame({
        "sampleID": metadata_test["sampleID"].astype(str),
        "patient": metadata_test["patient"].astype(str),
        "true_label": y_test,
        "predicted_label": y_pred,
        "true_cancer_type": [
            class_names[index] for index in y_test
        ],
        "predicted_cancer_type": [
            class_names[index] for index in y_pred
        ],
    })
    prediction_frame.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    # Consistent schema with the other multiclass prediction artifacts.
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=np.asarray(class_names, dtype=str),
        confusion_matrix=matrix,
        sample_ids=metadata_test["sampleID"].astype(str).to_numpy(),
        patient_ids=metadata_test["patient"].astype(str).to_numpy(),
    )
    summary = {
        "task": "cancer_type",
        "model": model_name,
        "n_classes": len(class_names),
        "class_names": class_names,
        "n_train_samples": int(len(y_ft)),
        "n_train_patients": int(
            metadata_ft["patient"].nunique()
        ),
        "n_test_samples": int(len(y_test)),
        "n_test_patients": int(
            metadata_test["patient"].nunique()
        ),
        "cv_folds": len(cv_splits),
        "best_C": float(
            search.best_params_["classifier__C"]
        ),
        "cv_balanced_accuracy": float(search.best_score_),
        "cv_balanced_accuracy_std": cv_std,
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(balanced_accuracy),
        "test_macro_f1": float(macro_f1),
        "confusion_matrix": matrix.tolist(),
        "best_params": search.best_params_,
    }
    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)
    return summary

# MAIN
def main():
    parser = argparse.ArgumentParser(
        description="Patient-grouped linear probes for TCGA representations."
    )
    parser.add_argument(
        "--model",
        choices=["all"] + list(MODEL_SPECS.keys()),
        default="all",
        help="Select one representation or evaluate all four.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for latent extraction.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=MAX_CV_SPLITS,
        help="Maximum number of grouped CV folds.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="GridSearchCV parallel jobs.",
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

    # Load dataset
    (
        X,
        ft_indices,
        test_indices,
        metadata_ft,
        metadata_test,
        y_ft,
        y_test,
        class_names,
    ) = load_data()

    # Create common CV folds
    groups = metadata_ft["patient"].astype(str).to_numpy()
    cv_splits = create_cv_splits(
        y_ft,
        groups,
        class_names,
        requested_splits=args.n_splits,
    )
    save_cv_fold_manifest(
        cv_splits,
        metadata_ft,
    )

    # Extract pretrained representations
    selected_models = (
        list(MODEL_SPECS.keys())
        if args.model == "all"
        else [args.model]
    )
    all_latents, manifest = extract_all_representations(
        X=X,
        ft_indices=ft_indices,
        test_indices=test_indices,
        batch_size=args.batch_size,
        device=device,
        selected_models=selected_models,
    )

    # The expression matrix is no longer needed.
    del X

    # Save embeddings and checkpoint manifest
    archive = {
        "class_names": np.asarray(class_names, dtype=str),
        "sample_ids_finetune": metadata_ft["sampleID"].astype(str).to_numpy(),
        "sample_ids_test": metadata_test["sampleID"].astype(str).to_numpy(),
        "patient_ids_finetune": metadata_ft["patient"].astype(str).to_numpy(),
        "patient_ids_test": metadata_test["patient"].astype(str).to_numpy(),
    }
    archive.update(all_latents)
    np.savez_compressed(
        OUTPUT_DIR / "latent_representations.npz",
        **archive,
    )
    pd.DataFrame(manifest).to_csv(
        OUTPUT_DIR / "checkpoint_manifest.csv",
        index=False,
    )

    # Train and evaluate linear probes
    all_results = []
    for model_key in selected_models:
        result = run_linear_probe(
            model_name=model_key,
            Z_ft=all_latents[model_key + "_finetune"],
            Z_test=all_latents[model_key + "_test"],
            y_ft=y_ft,
            y_test=y_test,
            metadata_ft=metadata_ft,
            metadata_test=metadata_test,
            class_names=class_names,
            cv_splits=cv_splits,
            n_jobs=args.n_jobs,
        )
        all_results.append(result)

    # Global comparison
    summary = pd.DataFrame([
        {
            "model": item["model"],
            "best_C": item["best_C"],
            "cv_balanced_accuracy": item["cv_balanced_accuracy"],
            "cv_balanced_accuracy_std": item["cv_balanced_accuracy_std"],
            "test_accuracy": item["test_accuracy"],
            "test_balanced_accuracy": item["test_balanced_accuracy"],
            "test_macro_f1": item["test_macro_f1"],
        }
        for item in all_results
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
        json.dump(all_results, file, indent=4)
    print("\n" + "=" * 70)
    print("LINEAR PROBE EXPERIMENTS COMPLETED")
    print("=" * 70)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()