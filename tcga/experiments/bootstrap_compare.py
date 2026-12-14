from __future__ import annotations
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from tcga.config import N_CLASSES, SEED
from tcga.paths import (
    finetuning_run_dir,
    baseline_run_dir,
    bootstrap_run_dir,
)

# CONFIGURATION
N_BOOTSTRAPS = 5000
METRIC_NAMES = [
    "Accuracy",
    "Balanced accuracy",
    "Macro-F1",
]
MODEL_LABELS = {
    "euclidean_vae": "Euclidean VAE",
    "euclidean_realnvp": "Euclidean + RealNVP",
    "hyperbolic_vae": "Hyperbolic VAE",
    "hyperbolic_tangentrealnvp": "Hyperbolic + TangentRealNVP",
    "raw_expression": "Raw expression + Logistic Regression",
    "pca_logistic": "PCA + Logistic Regression",
}
LATENT_MODEL_KEYS = [
    "euclidean_vae",
    "euclidean_realnvp",
    "hyperbolic_vae",
    "hyperbolic_tangentrealnvp",
]

def get_prediction_paths(seed):
    """
    Return prediction paths for the latent models and conventional
    baselines.
    """
    model_paths = {
        key: finetuning_run_dir(key, seed) / "test_predictions.npz"
        for key in LATENT_MODEL_KEYS
    }
    baseline_root = baseline_run_dir("cancer_type", seed)
    baseline_paths = {
        "raw_expression": (
            baseline_root
            / "raw_logistic"
            / "test_predictions.npz"
        ),
        "pca_logistic": (
            baseline_root
            / "pca_logistic"
            / "test_predictions.npz"
        ),
    }
    return model_paths, baseline_paths

# COMMAND-LINE ARGUMENTS
def parse_args():
    parser = argparse.ArgumentParser(
        description="Paired patient-level bootstrap comparison."
    )
    parser.add_argument(
        "--n-bootstraps",
        type=int,
        default=N_BOOTSTRAPS,
        help="Number of bootstrap iterations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Experiment seed used to locate prediction files.",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Compare only the four latent models.",
    )
    parser.add_argument(
        "--require-baseline",
        action="store_true",
        help="Fail if either conventional baseline is missing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional custom output directory.",
    )
    args = parser.parse_args()
    if args.n_bootstraps < 1:
        parser.error("--n-bootstraps must be positive.")
    if args.skip_baseline and args.require_baseline:
        parser.error(
            "--skip-baseline and --require-baseline cannot be used together."
        )
    return args

# LOADING PREDICTIONS
def decode_strings(array):
    """Convert strings or byte arrays into clean Python strings."""
    values = []
    for value in np.asarray(array).reshape(-1):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        values.append(str(value).strip())
    return np.asarray(values, dtype=str)

def load_predictions(path):
    """
    Load predictions from an NPZ file.
    Required fields:
        y_true
        y_pred
        class_names
        sample_ids
        patient_ids
    The identifiers are required because the bootstrap unit is the
    patient, not the individual sample.
    """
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
                "{} is missing required fields: {}. "
                "Available fields: {}".format(
                    path,
                    missing,
                    data.files,
                )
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

    # Check array lengths
    for key in [
        "y_pred",
        "sample_ids",
        "patient_ids",
    ]:
        if len(result[key]) != n_samples:
            raise ValueError(
                "{} has inconsistent array lengths: "
                "y_true={}, {}={}".format(
                    path,
                    n_samples,
                    key,
                    len(result[key]),
                )
            )

    # Check class names
    class_names = result["class_names"]
    if len(class_names) == 0:
        raise ValueError(
            "{} contains no class names.".format(path)
        )
    if len(set(class_names.tolist())) != len(class_names):
        raise ValueError(
            "{} contains duplicate class names.".format(path)
        )
    if len(class_names) != N_CLASSES:
        raise ValueError(
            "{} contains {} classes, but N_CLASSES={}.".format(
                path,
                len(class_names),
                N_CLASSES,
            )
        )

    # Check label indices
    for key in ["y_true", "y_pred"]:
        labels = result[key]
        if len(labels) == 0:
            raise ValueError(
                "{} contains empty {}.".format(path, key)
            )
        if labels.min() < 0 or labels.max() >= len(class_names):
            raise ValueError(
                "{} contains out-of-range values in {}.".format(
                    path,
                    key,
                )
            )

    # Check identifiers
    for key in ["sample_ids", "patient_ids"]:
        identifiers = result[key]
        if np.any(identifiers == ""):
            raise ValueError(
                "{} contains empty identifiers in {}.".format(
                    path,
                    key,
                )
            )
    if len(np.unique(result["sample_ids"])) != n_samples:
        raise ValueError(
            "{} contains duplicate sample IDs.".format(path)
        )
    if n_samples == 0:
        raise ValueError(
            "{} contains no predictions.".format(path)
        )
    return result

# ALIGNING PREDICTIONS
def remap_labels(labels, source_class_names, canonical_class_names):
    """
    Convert integer labels from one class ordering into another.
    This allows prediction files to use different class-name orders
    without silently comparing different classes.
    """
    canonical_indices = {
        name: index
        for index, name in enumerate(canonical_class_names)
    }
    source_class_names = list(source_class_names)
    remapping = np.asarray([
        canonical_indices[name]
        for name in source_class_names
    ])
    return remapping[np.asarray(labels, dtype=np.int64)]

def align_predictions(predictions):
    """
    Align all prediction files using sample IDs.
    The first prediction file defines the reference sample ordering
    and canonical class ordering.
    Returns a new dictionary. The original prediction dictionaries
    are not modified.
    """
    if not predictions:
        raise ValueError("No prediction files were loaded.")
    reference_name = next(iter(predictions))
    reference = predictions[reference_name]
    canonical_class_names = reference["class_names"].copy()
    reference_sample_ids = reference["sample_ids"].copy()
    reference_patient_ids = reference["patient_ids"].copy()
    n_samples = len(reference_sample_ids)
    canonical_classes = set(canonical_class_names.tolist())
    reference_y_true = remap_labels(
        reference["y_true"],
        reference["class_names"],
        canonical_class_names,
    )
    aligned = {}
    for name, prediction in predictions.items():

        # Check class sets
        current_classes = set(
            prediction["class_names"].tolist()
        )
        if current_classes != canonical_classes:
            missing = canonical_classes - current_classes
            extra = current_classes - canonical_classes
            raise ValueError(
                "{} has a different class set. "
                "Missing: {}. Extra: {}.".format(
                    name,
                    sorted(missing),
                    sorted(extra),
                )
            )

        # Check sample ID sets
        current_sample_ids = prediction["sample_ids"]
        if len(current_sample_ids) != n_samples:
            raise ValueError(
                "{} has {} samples, expected {}.".format(
                    name,
                    len(current_sample_ids),
                    n_samples,
                )
            )
        current_positions = {
            sample_id: index
            for index, sample_id in enumerate(current_sample_ids)
        }
        reference_set = set(reference_sample_ids.tolist())
        current_set = set(current_sample_ids.tolist())
        if reference_set != current_set:
            missing = reference_set - current_set
            extra = current_set - reference_set
            raise ValueError(
                "{} has a different test sample set. "
                "Missing samples: {}. Extra samples: {}.".format(
                    name,
                    len(missing),
                    len(extra),
                )
            )

        # Reorder prediction arrays to reference ordering
        order = np.asarray([
            current_positions[sample_id]
            for sample_id in reference_sample_ids
        ])
        y_true = prediction["y_true"][order]
        y_pred = prediction["y_pred"][order]
        sample_ids = prediction["sample_ids"][order]
        patient_ids = prediction["patient_ids"][order]

        # Convert class indices to canonical ordering
        y_true = remap_labels(
            y_true,
            prediction["class_names"],
            canonical_class_names,
        )
        y_pred = remap_labels(
            y_pred,
            prediction["class_names"],
            canonical_class_names,
        )

        # Validate sample and patient identifiers
        if not np.array_equal(
            sample_ids,
            reference_sample_ids,
        ):
            raise RuntimeError(
                "Sample alignment failed for {}.".format(name)
            )
        if not np.array_equal(
            patient_ids,
            reference_patient_ids,
        ):
            raise ValueError(
                "{} associates one or more test samples with "
                "different patient IDs.".format(name)
            )

        # Validate true labels
        if not np.array_equal(y_true, reference_y_true):
            raise ValueError(
                "{} has different true labels after alignment. "
                "The prediction files may not use the same test set.".format(
                    name
                )
            )
        aligned[name] = {
            "y_true": y_true.copy(),
            "y_pred": y_pred.copy(),
            "sample_ids": sample_ids.copy(),
            "patient_ids": patient_ids.copy(),
            "class_names": canonical_class_names.copy(),
        }
        print(
            "Aligned {:30s}: {:5d} samples".format(
                name,
                len(y_true),
            )
        )
    return aligned

# METRICS
def calculate_metrics(y_true, y_pred):
    """
    Calculate classification metrics.
    During bootstrap resampling, a rare class may be absent from a
    particular replicate. Balanced accuracy and macro-F1 are therefore
    calculated over the classes present in that replicate.
    The original test set is checked separately to ensure all
    configured classes are present.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) == 0:
        raise ValueError("Cannot calculate metrics on an empty set.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred have different lengths."
        )
    present_classes = np.unique(y_true)
    accuracy = accuracy_score(
        y_true,
        y_pred,
    )
    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred,
    )
    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=present_classes,
        average="macro",
        zero_division=0,
    )
    return np.asarray(
        [
            accuracy,
            balanced_accuracy,
            macro_f1,
        ],
        dtype=np.float64,
    )

# PATIENT-LEVEL BOOTSTRAP
def run_patient_bootstrap(
    models,
    n_bootstraps,
    seed,
):
    """
    Perform paired patient-level bootstrap resampling.
    Each bootstrap replicate samples unique patients with replacement.
    All samples belonging to a selected patient are retained together.
    Every model is evaluated on exactly the same sampled patients.
    """
    if not models:
        raise ValueError("No models available for bootstrap.")
    reference = next(iter(models.values()))
    patient_ids = reference["patient_ids"]
    unique_patients = np.unique(patient_ids)
    if len(unique_patients) == 0:
        raise ValueError("No patients available for bootstrap.")

    # Map each patient to the sample indices belonging to that patient.
    patient_groups = {
        patient: np.flatnonzero(patient_ids == patient)
        for patient in unique_patients
    }
    rng = np.random.default_rng(seed)
    model_names = list(models.keys())
    bootstrap_scores = {
        name: np.zeros(
            (n_bootstraps, len(METRIC_NAMES)),
            dtype=np.float64,
        )
        for name in model_names
    }
    print("\nStarting patient-level bootstrap")
    print("Patients: {}".format(len(unique_patients)))
    print("Samples: {}".format(len(patient_ids)))
    print("Iterations: {}".format(n_bootstraps))

    # Bootstrap iterations
    for b in range(n_bootstraps):
        sampled_patients = rng.choice(
            unique_patients,
            size=len(unique_patients),
            replace=True,
        )

        # Concatenate all samples belonging to each selected patient.
        indices = np.concatenate([
            patient_groups[patient]
            for patient in sampled_patients
        ])

        # Evaluate every model on exactly the same resampled patients.
        for name, model in models.items():
            bootstrap_scores[name][b] = calculate_metrics(
                model["y_true"][indices],
                model["y_pred"][indices],
            )
        if (
            (b + 1) % 1000 == 0
            or b + 1 == n_bootstraps
        ):
            print(
                "Completed {}/{} bootstrap iterations".format(
                    b + 1,
                    n_bootstraps,
                )
            )
    return bootstrap_scores

# ORIGINAL TEST-SET METRICS
def calculate_original_metrics(models):
    """
    Calculate metrics on the original test set.
    Unlike individual bootstrap replicates, the full test set must
    contain all configured classes.
    """
    original_metrics = {}
    for name, model in models.items():
        y_true = model["y_true"]
        present_classes = np.unique(y_true)
        expected_classes = np.arange(N_CLASSES)
        if not np.array_equal(
            present_classes,
            expected_classes,
        ):
            raise ValueError(
                "{} does not contain all {} classes in its test set. "
                "Present classes: {}.".format(
                    name,
                    N_CLASSES,
                    len(present_classes),
                )
            )
        original_metrics[name] = calculate_metrics(
            model["y_true"],
            model["y_pred"],
        )
    return original_metrics

# REPORTING
def print_original_metrics(original_metrics):
    print("\n" + "=" * 80)
    print("ORIGINAL TEST-SET METRICS")
    print("=" * 80)
    for name, scores in original_metrics.items():
        label = MODEL_LABELS[name]
        print("\n{}".format(label))
        for metric, score in zip(METRIC_NAMES, scores):
            print(
                "  {:22s}: {:.3f}%".format(
                    metric,
                    score * 100,
                )
            )

def calculate_confidence_intervals(
    bootstrap_scores,
    original_metrics,
):
    """Calculate percentile confidence intervals for each model."""
    rows = []
    for name, scores in bootstrap_scores.items():
        for index, metric in enumerate(METRIC_NAMES):
            low, high = np.percentile(
                scores[:, index],
                [2.5, 97.5],
            )
            rows.append({
                "model_key": name,
                "model": MODEL_LABELS[name],
                "metric": metric,
                "test_score": float(
                    original_metrics[name][index]
                ),
                "ci_lower": float(low),
                "ci_upper": float(high),
            })
    return pd.DataFrame(rows)

def calculate_paired_differences(
    bootstrap_scores,
    original_metrics,
):
    """
    Calculate paired bootstrap differences between every model pair.
    Differences are defined as:
        model_a - model_b
    The bootstrap fraction where A > B is descriptive. It is not
    a p-value.
    """
    rows = []
    model_names = list(bootstrap_scores.keys())
    for model_a, model_b in combinations(model_names, 2):
        differences = (
            bootstrap_scores[model_a]
            - bootstrap_scores[model_b]
        )
        original_difference = (
            original_metrics[model_a]
            - original_metrics[model_b]
        )
        for index, metric in enumerate(METRIC_NAMES):
            low, high = np.percentile(
                differences[:, index],
                [2.5, 97.5],
            )
            fraction_positive = np.mean(
                differences[:, index] > 0
            )
            rows.append({
                "model_a_key": model_a,
                "model_a": MODEL_LABELS[model_a],
                "model_b_key": model_b,
                "model_b": MODEL_LABELS[model_b],
                "metric": metric,
                "observed_difference": float(
                    original_difference[index]
                ),
                "ci_lower": float(low),
                "ci_upper": float(high),
                "bootstrap_fraction_a_gt_b": float(
                    fraction_positive
                ),
            })
    return pd.DataFrame(rows)

def print_confidence_intervals(confidence_intervals):
    print("\n" + "=" * 80)
    print("PATIENT-LEVEL BOOTSTRAP: 95% CONFIDENCE INTERVALS")
    print("=" * 80)
    for model in confidence_intervals["model"].unique():
        print("\n{}".format(model))
        subset = confidence_intervals[
            confidence_intervals["model"] == model
        ]
        for _, row in subset.iterrows():
            print(
                "  {:22s}: {:.3f}% – {:.3f}%".format(
                    row["metric"],
                    row["ci_lower"] * 100,
                    row["ci_upper"] * 100,
                )
            )

def print_paired_differences(paired_differences):
    print("\n" + "=" * 80)
    print("PAIRED MODEL DIFFERENCES")
    print("=" * 80)
    for _, row in paired_differences.iterrows():
        print(
            "\n{} MINUS {}".format(
                row["model_a"],
                row["model_b"],
            )
        )
        print(
            "  {:22s}: observed {:+.3f} pp; "
            "95% CI [{:+.3f}, {:+.3f}] pp; "
            "bootstrap fraction A > B: {:.3f}".format(
                row["metric"],
                row["observed_difference"] * 100,
                row["ci_lower"] * 100,
                row["ci_upper"] * 100,
                row["bootstrap_fraction_a_gt_b"],
            )
        )

# SAVING RESULTS
def save_results(
    output_dir,
    models,
    bootstrap_scores,
    original_metrics,
    confidence_intervals,
    paired_differences,
    prediction_files,
    n_bootstraps,
    seed,
):
    """Save all bootstrap outputs and configuration."""
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Original test-set metrics
    original_rows = []
    for name, scores in original_metrics.items():
        original_rows.append({
            "model_key": name,
            "model": MODEL_LABELS[name],
            "accuracy": float(scores[0]),
            "balanced_accuracy": float(scores[1]),
            "macro_f1": float(scores[2]),
        })
    pd.DataFrame(original_rows).to_csv(
        output_dir / "original_metrics.csv",
        index=False,
    )

    # Confidence intervals
    confidence_intervals.to_csv(
        output_dir / "confidence_intervals.csv",
        index=False,
    )

    # Paired differences
    paired_differences.to_csv(
        output_dir / "paired_differences.csv",
        index=False,
    )

    # Raw bootstrap scores
    np.savez_compressed(
        output_dir / "bootstrap_scores.npz",
        **{
            name: scores
            for name, scores in bootstrap_scores.items()
        },
    )

    # Configuration and provenance
    reference = next(iter(models.values()))
    config = {
        "n_bootstraps": int(n_bootstraps),
        "seed": int(seed),
        "bootstrap_unit": "patient",
        "n_samples": int(len(reference["sample_ids"])),
        "n_patients": int(
            len(np.unique(reference["patient_ids"]))
        ),
        "n_classes": int(N_CLASSES),
        "class_names": reference["class_names"].tolist(),
        "models": list(models.keys()),
        "model_labels": {
            name: MODEL_LABELS[name]
            for name in models
        },
        "prediction_files": {
            name: str(path)
            for name, path in prediction_files.items()
        },
        "macro_f1_bootstrap_policy": (
            "Calculate macro-F1 over classes present in each "
            "bootstrap replicate. The original test set must "
            "contain all configured classes."
        ),
        "paired_difference_convention": (
            "model_a minus model_b"
        ),
        "bootstrap_fraction_note": (
            "The fraction of bootstrap replicates where model A "
            "outperforms model B is descriptive and is not a p-value."
        ),
    }
    with open(
        output_dir / "bootstrap_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            indent=4,
        )
    print("\nSaved bootstrap outputs to:")
    print(output_dir)

# MAIN
def main():
    args = parse_args()
    model_paths, baseline_paths = get_prediction_paths(args.seed)
    if args.output_dir is None:
        output_dir = bootstrap_run_dir(args.seed)
    else:
        output_dir = args.output_dir.expanduser().resolve()

    # Load latent-model predictions
    print("\nLoading latent-model predictions")
    predictions = {}
    prediction_files = {}
    for name, path in model_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                "Required latent-model prediction file is missing:\n{}".format(
                    path
                )
            )
        predictions[name] = load_predictions(path)
        prediction_files[name] = path
        print(
            "Loaded {:30s}: {}".format(
                name,
                path,
            )
        )

    # Load conventional baselines
    if args.skip_baseline:
        print("\nSkipping conventional baselines.")
    else:
        print("\nLoading conventional baselines")
        missing_baselines = []
        for name, path in baseline_paths.items():
            if not path.exists():
                missing_baselines.append(path)
                print(
                    "WARNING: baseline prediction file not found: {}".format(
                        path
                    )
                )
                continue
            predictions[name] = load_predictions(path)
            prediction_files[name] = path
            print(
                "Loaded {:30s}: {}".format(
                    name,
                    path,
                )
            )
        if args.require_baseline and missing_baselines:
            missing_text = "\n".join(
                str(path)
                for path in missing_baselines
            )
            raise FileNotFoundError(
                "Required baseline prediction files are missing:\n{}".format(
                    missing_text
                )
            )
    if len(predictions) < 1:
        raise RuntimeError("No prediction files available.")

    # Align test predictions
    print("\n" + "=" * 80)
    print("ALIGNING TEST PREDICTIONS")
    print("=" * 80)
    models = align_predictions(predictions)
    reference = next(iter(models.values()))
    print("\nAlignment successful.")
    print("Test samples: {}".format(len(reference["sample_ids"])))
    print(
        "Unique patients: {}".format(
            len(np.unique(reference["patient_ids"]))
        )
    )
    print("Classes: {}".format(len(reference["class_names"])))
    print("Models included: {}".format(len(models)))

    # Original metrics
    original_metrics = calculate_original_metrics(models)
    print_original_metrics(original_metrics)

    # Patient-level bootstrap
    bootstrap_scores = run_patient_bootstrap(
        models=models,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
    )

    # Confidence intervals
    confidence_intervals = calculate_confidence_intervals(
        bootstrap_scores,
        original_metrics,
    )
    print_confidence_intervals(confidence_intervals)

    # Paired model differences
    paired_differences = calculate_paired_differences(
        bootstrap_scores,
        original_metrics,
    )
    print_paired_differences(paired_differences)

    # Save outputs
    save_results(
        output_dir=output_dir,
        models=models,
        bootstrap_scores=bootstrap_scores,
        original_metrics=original_metrics,
        confidence_intervals=confidence_intervals,
        paired_differences=paired_differences,
        prediction_files=prediction_files,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
    )
    print("\nBootstrap evaluation completed.")

if __name__ == "__main__":
    main()