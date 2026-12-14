import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from tcga.config import N_CLASSES, SEED
from tcga.paths import (
    EVALUATION_DIR,
    finetuning_run_dir,
    baseline_run_dir,
)

# PREDICTION FILE LOCATIONS
def get_model_predictions(seed):
    """Return the four fine-tuned VAE prediction files for a seed."""
    configurations = {
        "euclidean_vae": "Euclidean VAE",
        "euclidean_realnvp": "Euclidean + RealNVP",
        "hyperbolic_vae": "Hyperbolic VAE",
        "hyperbolic_tangentrealnvp": (
            "Hyperbolic + TangentRealNVP"
        ),
    }
    return {
        key: {
            "label": label,
            "path": (
                finetuning_run_dir(key, seed)
                / "test_predictions.npz"
            ),
        }
        for key, label in configurations.items()
    }

def get_baseline_predictions(seed):
    """Return the conventional baseline prediction files for a seed."""
    baseline_root = baseline_run_dir("cancer_type", seed)
    return {
        "raw_expression": {
            "label": "Raw expression + Logistic Regression",
            "path": (
                baseline_root
                / "raw_logistic"
                / "test_predictions.npz"
            ),
        },
        "pca_logistic": {
            "label": "PCA + Logistic Regression",
            "path": (
                baseline_root
                / "pca_logistic"
                / "test_predictions.npz"
            ),
        },
    }

# UTILITIES
def decode_strings(values):
    """Decode NumPy string/byte arrays into a flat string array."""
    result = []
    for value in np.asarray(values).reshape(-1):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        result.append(str(value).strip())
    return np.asarray(result, dtype=str)

def load_predictions(path):
    """Load and validate one model's held-out test predictions."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "Prediction file not found: {}".format(path)
        )
    with np.load(path, allow_pickle=True) as data:
        required = [
            "y_true",
            "y_pred",
            "class_names",
            "sample_ids",
            "patient_ids",
        ]
        missing = [
            key for key in required
            if key not in data.files
        ]
        if missing:
            raise ValueError(
                "{} is missing required fields: {}. Available fields: {}"
                .format(path, missing, data.files)
            )
        result = {
            "y_true": np.asarray(
                data["y_true"]
            ).reshape(-1).astype(np.int64),
            "y_pred": np.asarray(
                data["y_pred"]
            ).reshape(-1).astype(np.int64),
            "class_names": decode_strings(
                data["class_names"]
            ),
            "sample_ids": decode_strings(
                data["sample_ids"]
            ),
            "patient_ids": decode_strings(
                data["patient_ids"]
            ),
        }
    n_samples = len(result["y_true"])
    if n_samples == 0:
        raise ValueError(
            "{} contains no predictions.".format(path)
        )
    for key in ["y_pred", "sample_ids", "patient_ids"]:
        if len(result[key]) != n_samples:
            raise ValueError(
                "{} has inconsistent array length for {}."
                .format(path, key)
            )
    class_names = result["class_names"]
    if len(class_names) != N_CLASSES:
        raise ValueError(
            "{}: expected {} classes, found {}."
            .format(path, N_CLASSES, len(class_names))
        )
    if len(set(class_names.tolist())) != N_CLASSES:
        raise ValueError(
            "{} contains duplicate class names.".format(path)
        )
    if np.any(np.char.strip(class_names) == ""):
        raise ValueError(
            "{} contains empty class names.".format(path)
        )
    for key in ["sample_ids", "patient_ids"]:
        if np.any(np.char.strip(result[key]) == ""):
            raise ValueError(
                "{} contains empty identifiers in {}."
                .format(path, key)
            )
    if len(np.unique(result["sample_ids"])) != n_samples:
        raise ValueError(
            "{} contains duplicate sample IDs.".format(path)
        )
    for key in ["y_true", "y_pred"]:
        labels = result[key]
        if np.any(labels < 0) or np.any(labels >= N_CLASSES):
            raise ValueError(
                "{} contains invalid class indices in {}."
                .format(path, key)
            )
    return result

# ALIGN TEST SETS
def align_predictions(models):
    """
    Align all models to the same test sample ordering.
    Sample IDs determine row alignment. Class names determine label
    remapping. Patient IDs and true labels are then checked explicitly.
    """
    if not models:
        raise ValueError("No prediction files were loaded.")
    reference_name = next(iter(models))
    reference = models[reference_name]
    reference_samples = reference["sample_ids"].copy()
    reference_patients = reference["patient_ids"].copy()
    reference_classes = reference["class_names"].copy()
    reference_sample_set = set(reference_samples.tolist())
    reference_class_map = {
        name: index
        for index, name in enumerate(reference_classes.tolist())
    }
    reference_y_true = reference["y_true"].copy()
    print("\nReference test set:", reference_name)
    print("Samples:", len(reference_samples))
    print("Patients:", len(np.unique(reference_patients)))
    print("Classes:", len(reference_classes))
    for name, result in models.items():
        source_classes = result["class_names"].tolist()
        if set(source_classes) != set(reference_classes.tolist()):
            raise ValueError(
                "{} has a different set of cancer classes.".format(name)
            )
        source_to_reference = np.asarray([
            reference_class_map[class_name]
            for class_name in source_classes
        ], dtype=np.int64)
        source_samples = result["sample_ids"]
        source_sample_set = set(source_samples.tolist())
        if source_sample_set != reference_sample_set:
            missing = reference_sample_set - source_sample_set
            extra = source_sample_set - reference_sample_set
            raise ValueError(
                "{} does not contain exactly the same test samples as {}. "
                "Missing: {}. Extra: {}."
                .format(name, reference_name, len(missing), len(extra))
            )
        source_positions = {
            sample_id: index
            for index, sample_id in enumerate(source_samples.tolist())
        }
        order = np.asarray([
            source_positions[sample_id]
            for sample_id in reference_samples.tolist()
        ], dtype=np.int64)
        result["y_true"] = source_to_reference[
            result["y_true"][order]
        ]
        result["y_pred"] = source_to_reference[
            result["y_pred"][order]
        ]
        result["patient_ids"] = result["patient_ids"][order]
        result["sample_ids"] = result["sample_ids"][order]
        result["class_names"] = reference_classes.copy()
        if not np.array_equal(
            result["sample_ids"],
            reference_samples,
        ):
            raise RuntimeError(
                "Sample alignment failed for {}.".format(name)
            )
        if not np.array_equal(
            result["patient_ids"],
            reference_patients,
        ):
            raise ValueError(
                "{} associates one or more test samples with different "
                "patient IDs after alignment.".format(name)
            )
        if not np.array_equal(
            result["y_true"],
            reference_y_true,
        ):
            raise ValueError(
                "{} has different true labels after alignment. "
                "The prediction files may refer to different test data "
                "or class mappings.".format(name)
            )
        print("Aligned:", name)
    return models

# METRICS AND PER-MODEL OUTPUTS
def calculate_metrics(name, label, predictions, output_dir):
    """Calculate summary/per-class metrics and save model diagnostics."""
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    class_names = predictions["class_names"]
    labels = np.arange(N_CLASSES)
    present_classes = np.unique(y_true)
    expected_classes = np.arange(N_CLASSES)
    if not np.array_equal(present_classes, expected_classes):
        raise ValueError(
            "{} does not contain all {} configured classes in its test set."
            .format(name, N_CLASSES)
        )
    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names.tolist(),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names.tolist(),
        digits=4,
        zero_division=0,
    )
    confusion = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )
    summary = {
        "model": name,
        "label": label,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "n_samples": int(len(y_true)),
        "n_patients": int(len(np.unique(predictions["patient_ids"]))),
        "n_classes_present": int(len(present_classes)),
    }
    class_rows = []
    for class_name in class_names.tolist():
        class_result = report[class_name]
        class_rows.append({
            "model": name,
            "label": label,
            "class": class_name,
            "precision": float(class_result["precision"]),
            "recall": float(class_result["recall"]),
            "f1": float(class_result["f1-score"]),
            "support": int(class_result["support"]),
        })
    confusion_df = pd.DataFrame(
        confusion,
        index=class_names,
        columns=class_names,
    )
    confusion_df.index.name = "true_class"
    confusion_df.to_csv(
        output_dir / "{}_confusion_matrix.csv".format(name),
        encoding="utf-8",
    )
    with open(
        output_dir / "{}_classification_report.txt".format(name),
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(report_text)
    pd.DataFrame(report).T.to_csv(
        output_dir / "{}_classification_report.csv".format(name),
        encoding="utf-8",
    )
    return summary, class_rows

# MAIN
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Align and evaluate TCGA cancer-type predictions from the "
            "four fine-tuned VAEs and conventional baselines."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Experiment seed used to locate prediction files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional custom output directory.",
    )
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        default=None,
        help="Optional override for the raw-expression baseline predictions.",
    )
    parser.add_argument(
        "--pca-baseline-predictions",
        type=Path,
        default=None,
        help="Optional override for the PCA baseline predictions.",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Evaluate only the four fine-tuned VAE models.",
    )
    parser.add_argument(
        "--require-baseline",
        action="store_true",
        help="Fail if either conventional baseline prediction file is missing.",
    )
    args = parser.parse_args(argv)
    if args.skip_baseline and args.require_baseline:
        parser.error(
            "--skip-baseline and --require-baseline cannot be used together."
        )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (
            EVALUATION_DIR
            / "cancer_type"
            / "seed{}".format(args.seed)
        )
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    model_specs = get_model_predictions(args.seed)
    baseline_specs = get_baseline_predictions(args.seed)
    if args.baseline_predictions is not None:
        baseline_specs["raw_expression"]["path"] = (
            args.baseline_predictions.expanduser().resolve()
        )
    if args.pca_baseline_predictions is not None:
        baseline_specs["pca_logistic"]["path"] = (
            args.pca_baseline_predictions.expanduser().resolve()
        )

    # Load required fine-tuned VAE predictions
    print("\nLoading fine-tuned VAE predictions...")
    models = {}
    prediction_files = {}
    missing_vae_files = []
    for name, configuration in model_specs.items():
        path = configuration["path"]
        if not path.exists():
            missing_vae_files.append(path)
            continue
        print("\nLoading:", configuration["label"])
        models[name] = load_predictions(path)
        prediction_files[name] = path
    if missing_vae_files:
        missing_text = "\n".join(str(path) for path in missing_vae_files)
        raise FileNotFoundError(
            "Missing required fine-tuned VAE prediction files:\n{}"
            .format(missing_text)
        )

    # Load conventional baselines
    if args.skip_baseline:
        print("\nSkipping conventional baselines.")
    else:
        print("\nLoading conventional baseline predictions...")
        missing_baselines = []
        for name, configuration in baseline_specs.items():
            path = configuration["path"]
            if not path.exists():
                missing_baselines.append(path)
                print("WARNING: baseline prediction file not found:", path)
                continue
            print("\nLoading:", configuration["label"])
            models[name] = load_predictions(path)
            prediction_files[name] = path
        if args.require_baseline and missing_baselines:
            missing_text = "\n".join(
                str(path) for path in missing_baselines
            )
            raise FileNotFoundError(
                "Required conventional baseline prediction files are missing:\n{}"
                .format(missing_text)
            )
        if missing_baselines and not args.require_baseline:
            print(
                "\nWARNING: one or more conventional baselines were unavailable; "
                "continuing with the available models."
            )

    # Align test samples and class indices
    models = align_predictions(models)
    reference = next(iter(models.values()))
    print("\nAlignment successful.")
    print("Test samples:", len(reference["sample_ids"]))
    print("Test patients:", len(np.unique(reference["patient_ids"])))
    print("Classes:", len(reference["class_names"]))
    print("Models included:", len(models))

    # Calculate metrics
    metrics_rows = []
    class_rows = []
    print("\nCalculating metrics...")
    for name, predictions in models.items():
        if name in model_specs:
            label = model_specs[name]["label"]
        else:
            label = baseline_specs[name]["label"]
        print("\nEvaluating:", label)
        summary, per_class = calculate_metrics(
            name=name,
            label=label,
            predictions=predictions,
            output_dir=output_dir,
        )
        metrics_rows.append(summary)
        class_rows.extend(per_class)

    # Save summary metrics
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df = metrics_df.sort_values(
        by="balanced_accuracy",
        ascending=False,
    ).reset_index(drop=True)
    metrics_df.to_csv(
        output_dir / "metrics.csv",
        index=False,
    )

    # Save per-class metrics
    class_metrics_df = pd.DataFrame(class_rows)
    class_metrics_df.to_csv(
        output_dir / "class_metrics.csv",
        index=False,
    )

    # Save aligned predictions
    predictions_df = pd.DataFrame({
        "sampleID": reference["sample_ids"],
        "patient": reference["patient_ids"],
        "y_true": reference["y_true"],
        "true_class": reference["class_names"][reference["y_true"]],
    })
    for name, predictions in models.items():
        predictions_df["pred_{}".format(name)] = predictions["y_pred"]
        predictions_df["predicted_class_{}".format(name)] = (
            predictions["class_names"][predictions["y_pred"]]
        )
    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    # Save JSON summary and provenance
    summary = {
        "task": "cancer_type_classification",
        "seed": int(args.seed),
        "n_classes": int(N_CLASSES),
        "class_names": reference["class_names"].tolist(),
        "n_test_samples": int(len(reference["y_true"])),
        "n_test_patients": int(len(np.unique(reference["patient_ids"]))),
        "models": metrics_rows,
        "prediction_files": {
            name: str(path)
            for name, path in prediction_files.items()
        },
        "output_dir": str(output_dir),
    }
    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=4,
        )

    # Console output
    print("\n" + "=" * 90)
    print("FINAL MODEL COMPARISON")
    print("=" * 90)
    display_columns = [
        "label",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
    ]
    print(
        metrics_df[display_columns].to_string(
            index=False,
            float_format=lambda value: "{:.4f}".format(value),
        )
    )
    print("\nResults saved to:")
    print(output_dir)

if __name__ == "__main__":
    main()
