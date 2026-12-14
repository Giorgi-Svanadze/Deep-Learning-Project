import argparse
import csv
import json
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from tcga.paths import PRETRAINING_DIR
from tcga.data import create_datasets
from tcga.models import build_vae
from tcga.losses import negative_elbo
from tcga.config import (
    INPUT_DIM,
    HIDDEN_DIM,
    LATENT_DIM,
    BETA,
    FLOW_BLOCKS,
    FLOW_HIDDEN_SIZE,
    FLOW_INTERNAL_LAYERS,
    FIXED_HYPERBOLIC_RADIUS,
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    SEED,
    PRETRAIN_EPOCHS,
    PRETRAIN_PATIENCE,
    VALIDATION_FRACTION,
    WEIGHT_DECAY,
    NUM_WORKERS,
)

# MODEL CONFIGURATIONS
MODEL_CONFIGS = {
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

# REPRODUCIBILITY
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# PRETRAINING TRAIN / VALIDATION SPLIT
def create_pretrain_split(dataset, metadata, seed=SEED):
    """
    Create a patient-level train/validation split.
    Keeps all samples from a patient together and attempts
    to preserve the sample-level Normal/Tumour distribution.
    This uses labels only for validation stratification.
    Labels are not used in the VAE training objective.
    """
    pretrain_metadata = metadata[
        metadata["partition"] == "pretrain"
    ].reset_index(drop=True)
    if "patient" not in pretrain_metadata.columns:
        raise ValueError("Metadata must contain a 'patient' column.")
    if pretrain_metadata["patient"].isna().any():
        raise ValueError("Pretraining metadata contains missing patient IDs.")
    groups = pretrain_metadata["patient"].astype(str).to_numpy()
    labels = (
        dataset.labels.detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(np.int64)
    )
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary Normal/Tumour labels.")

    if len(groups) != len(labels):
        raise ValueError(
            "Patient metadata and dataset have different lengths."
        )
    if len(np.unique(groups)) < 2:
        raise ValueError("Not enough unique patients for a patient-level split.")
    unique_groups = np.unique(groups)
    n_val_groups = max(
        1,
        int(round(len(unique_groups) * VALIDATION_FRACTION))
    )
    rng = np.random.RandomState(seed)
    overall_positive_rate = labels.mean()
    best_score = float("inf")
    best_val_mask = None
    for _ in range(200):
        selected_groups = rng.choice(
            unique_groups,
            size=n_val_groups,
            replace=False,
        )
        val_mask = np.isin(groups, selected_groups)
        if not val_mask.any() or val_mask.all():
            continue
        val_positive_rate = labels[val_mask].mean()
        val_fraction = val_mask.mean()
        score = (
            abs(val_fraction - VALIDATION_FRACTION)
            + abs(val_positive_rate - overall_positive_rate)
        )
        if score < best_score:
            best_score = score
            best_val_mask = val_mask
    if best_val_mask is None:
        raise RuntimeError(
            "Could not create patient-level validation split."
        )
    train_indices = np.where(~best_val_mask)[0].tolist()
    val_indices = np.where(best_val_mask)[0].tolist()
    train_groups = set(groups[~best_val_mask])
    val_groups = set(groups[best_val_mask])
    if not train_groups.isdisjoint(val_groups):
        raise RuntimeError("Patient leakage in validation split.")
    print("\nPRETRAINING SPLIT")
    print("-" * 50)
    print(
        "Train:",
        len(train_indices),
        "samples |",
        len(train_groups),
        "patients",
    )
    print(
        "Validation:",
        len(val_indices),
        "samples |",
        len(val_groups),
        "patients",
    )
    print("Train distribution:", np.bincount(labels[train_indices]))
    print("Validation distribution:", np.bincount(labels[val_indices]))
    return train_indices, val_indices

def save_pretrain_split(metadata, train_indices, val_indices):
    """
    Save the actual sample/patient assignments used
    for pretraining validation.
    """
    pretrain = metadata[
        metadata["partition"] == "pretrain"
    ].reset_index(drop=True).copy()
    pretrain["subset"] = "train"
    pretrain.loc[val_indices, "subset"] = "validation"
    path = PRETRAINING_DIR / "pretrain_split.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pretrain[
        ["sampleID", "patient", "subset"]
    ].to_csv(path, index=False)
    print("Saved validation split:", path)

# TANGENT REALNVP INITIALIZATION
def initialize_tangent_realnvp_identity(model):
    """
    Initialize the TangentRealNVP scale and translation
    outputs to zero, making the initial transformation
    approximately the identity.
    """
    if model.flow_model is None:
        raise ValueError("Model has no flow.")
    initialized = 0
    for branch_name in ("s", "t"):
        branch = getattr(model.flow_model, branch_name)
        output_layers = [
            layer
            for layer in branch.modules()
            if isinstance(layer, torch.nn.Linear)
            and layer.out_features == LATENT_DIM
        ]
        if len(output_layers) != FLOW_BLOCKS:
            raise RuntimeError(
                "Unexpected flow architecture in {}: {} output layers.".format(
                    branch_name,
                    len(output_layers),
                )
            )
        for layer in output_layers:
            torch.nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)
            initialized += 1
    print("Identity-initialized flow output layers:", initialized)

# ONE TRAINING / VALIDATION EPOCH
def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "reconstruction": 0.0,
        "kl": 0.0,
    }
    total_samples = 0
    grad_norms = []
    clipped_batches = 0
    skipped_batches = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_idx, batch in enumerate(loader):
            x = batch[0].to(device, non_blocking=True)
            if not torch.isfinite(x).all():
                raise FloatingPointError(
                    "Non-finite input at batch {}".format(batch_idx)
                )
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, metrics = negative_elbo(model, x)
            if training:
                loss.backward()
                bad_gradients = [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all()
                ]
                if bad_gradients:
                    raise FloatingPointError(
                        "Non-finite gradients: {}".format(bad_gradients)
                    )
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=MAX_GRAD_NORM,
                )
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    skipped_batches += 1
                    continue
                norm_value = float(grad_norm.item())
                grad_norms.append(norm_value)
                if norm_value > MAX_GRAD_NORM:
                    clipped_batches += 1
                optimizer.step()
                bad_parameters = [
                    name
                    for name, parameter in model.named_parameters()
                    if not torch.isfinite(parameter).all()
                ]
                if bad_parameters:
                    raise FloatingPointError(
                        "Non-finite model parameters: {}".format(
                            bad_parameters
                        )
                    )
            batch_size = x.size(0)
            for key in totals:
                totals[key] += float(metrics[key]) * batch_size
            total_samples += batch_size
    if total_samples == 0:
        raise RuntimeError("No valid batches processed.")
    result = {
        key: value / total_samples
        for key, value in totals.items()
    }
    if training:
        if grad_norms:
            grad_array = np.asarray(grad_norms)
            result.update({
                "grad_norm_median": float(np.median(grad_array)),
                "grad_norm_p95": float(np.percentile(grad_array, 95)),
                "grad_norm_max": float(np.max(grad_array)),
                "clipped_fraction": (
                    clipped_batches / len(grad_norms)
                ),
            })
        result["skipped_batches"] = skipped_batches
    return result

# CHECKPOINT AND HISTORY SAVING
def get_model_state(model):
    """
    Exclude batch-dependent flow buffers.
    The original flow implementations overwrite these buffers
    with current batch distribution parameters during forward().
    They are not learned model weights.
    """
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key not in (
            "flow_model.base_dist_mean",
            "flow_model.base_dist_var",
        )
    }

def save_checkpoint(
    path,
    model,
    configuration,
    optimizer,
    epoch,
    best_val_loss,
):
    payload = {
        "model_state_dict": get_model_state(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "configuration": configuration,
        "model_config": configuration,
        "model_type": configuration["model_type"],
        "flow_model": configuration["flow_model"],
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)

def save_history(path, history):
    temporary_path = path.with_suffix(".csv.tmp")
    with open(temporary_path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(history[0].keys()),
        )
        writer.writeheader()
        writer.writerows(history)
    temporary_path.replace(path)

# TRAIN ONE MODEL
def train_model(
    model_key,
    train_dataset,
    val_dataset,
    device,
    epochs,
    patience,
    batch_size,
    learning_rate,
    seed=SEED,
):
    model_config = MODEL_CONFIGS[model_key]
    model_type = model_config["model_type"]
    flow_model = model_config["flow_model"]
    configuration = {
        "model_key": model_key,
        "model_type": model_type,
        "flow_model": flow_model,
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM,
        "beta": BETA,
        "n_blocks": FLOW_BLOCKS,
        "flow_hidden_size": FLOW_HIDDEN_SIZE,
        "n_hidden": FLOW_INTERNAL_LAYERS,
        "flow_layer_type": "Linear",
        "radius": (
            FIXED_HYPERBOLIC_RADIUS
            if model_type == "hyperbolic"
            else None
        ),
        "radius_protocol": (
            "constant_radius_from_epoch_0"
            if model_type == "hyperbolic"
            else "not_applicable"
        ),
        "fixed_curvature": True,
        "learning_rate": learning_rate,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": batch_size,
        "max_grad_norm": MAX_GRAD_NORM,
        "epochs": epochs,
        "patience": patience,
        "seed": int(seed),
    }
    print("\n" + "=" * 65)
    print("TRAINING:", model_key)
    print("=" * 65)
    set_seed(seed)
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    model = build_vae(
        model_type=model_type,
        input_dim=INPUT_DIM,
        device=device,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        beta=BETA,
        flow_model=flow_model,
        n_blocks=FLOW_BLOCKS,
        flow_hidden_size=FLOW_HIDDEN_SIZE,
        n_hidden=FLOW_INTERNAL_LAYERS,
        flow_layer_type="Linear",
        radius=FIXED_HYPERBOLIC_RADIUS,
        fixed_curvature=True,
    )
    if model_type == "hyperbolic" and flow_model is not None:
        model.flow_model.radius = model.radius
    if flow_model == "TangentRealNVP":
        initialize_tangent_realnvp_identity(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )
    model_dir = PRETRAINING_DIR / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    best_path = model_dir / "best_model.pt"
    last_path = model_dir / "last_model.pt"
    history_path = model_dir / "history.csv"
    config_path = model_dir / "config.json"
    with open(config_path, "w") as handle:
        json.dump(configuration, handle, indent=4)
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    for epoch in range(epochs):
        # Reproducible latent sampling within each epoch.
        set_seed(seed + epoch)
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
        )
        set_seed(seed + 10000 + epoch)
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_reconstruction": train_metrics["reconstruction"],
            "train_kl": train_metrics["kl"],
            "val_loss": val_metrics["loss"],
            "val_reconstruction": val_metrics["reconstruction"],
            "val_kl": val_metrics["kl"],
            "grad_norm_median": train_metrics["grad_norm_median"],
            "grad_norm_p95": train_metrics["grad_norm_p95"],
            "grad_norm_max": train_metrics["grad_norm_max"],
            "clipped_fraction": train_metrics["clipped_fraction"],
            "skipped_batches": train_metrics["skipped_batches"],
        }
        history.append(row)
        print(
            "Epoch {:03d}/{:03d} | "
            "Train: {:.2f} | Val: {:.2f} | "
            "Recon: {:.2f} | KL: {:.2f}".format(
                epoch + 1,
                epochs,
                row["train_loss"],
                row["val_loss"],
                row["val_reconstruction"],
                row["val_kl"],
            )
        )
        print(
            "  Grad norm median: {:.2f} | P95: {:.2f} | "
            "Clipped: {:.1%} | Skipped: {}".format(
                row["grad_norm_median"],
                row["grad_norm_p95"],
                row["clipped_fraction"],
                row["skipped_batches"],
            )
        )
        if row["val_loss"] < best_val_loss:
            best_val_loss = row["val_loss"]
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            save_checkpoint(
                best_path,
                model,
                configuration,
                optimizer,
                best_epoch,
                best_val_loss,
            )
        else:
            epochs_without_improvement += 1
        # Save progress after every completed epoch.
        save_checkpoint(
            last_path,
            model,
            configuration,
            optimizer,
            epoch + 1,
            best_val_loss,
        )
        save_history(history_path, history)
        if epochs_without_improvement >= patience:
            print("Early stopping.")
            break
    print("\nFinished:", model_key)
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)
    print("Output:", model_dir)
    del model
    del optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "model": model_key,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }

# MAIN
def main():
    parser = argparse.ArgumentParser(
        description="Pretrain TCGA VAE models."
    )
    parser.add_argument(
        "--model",
        choices=["all"] + list(MODEL_CONFIGS.keys()),
        default="all",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )
    parser.add_argument("--epochs", type=int, default=PRETRAIN_EPOCHS)
    parser.add_argument("--patience", type=int, default=PRETRAIN_PATIENCE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.lr)
    PRETRAINING_DIR.mkdir(parents=True, exist_ok=True)
    # Load dataset once.
    datasets, metadata = create_datasets()
    train_indices, val_indices = create_pretrain_split(
        datasets["pretrain"],
        metadata,
        seed=args.seed,
    )
    save_pretrain_split(
        metadata,
        train_indices,
        val_indices,
    )
    train_dataset = Subset(
        datasets["pretrain"],
        train_indices,
    )
    val_dataset = Subset(
        datasets["pretrain"],
        val_indices,
    )
    selected_models = (
        list(MODEL_CONFIGS.keys())
        if args.model == "all"
        else [args.model]
    )
    results = []
    for model_key in selected_models:
        result = train_model(
            model_key=model_key,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            device=device,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
        )
        results.append(result)
    print("\n" + "=" * 65)
    print("PRETRAINING SUMMARY")
    print("=" * 65)
    for result in results:
        print(
            "{} | Best epoch: {} | Validation loss: {:.2f}".format(
                result["model"],
                result["best_epoch"],
                result["best_val_loss"],
            )
        )

if __name__ == "__main__":
    main()