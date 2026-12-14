import argparse
import gc
import math
import torch
from tcga.data import create_dataloaders
from tcga.models import build_vae
from tcga.losses import negative_elbo
from tcga.representations import encode_raw
from tcga.train import (
    MODEL_CONFIGS,
    initialize_tangent_realnvp_identity,
    set_seed,
)
from tcga.config import (
    INPUT_DIM,
    LATENT_DIM,
    BETA,
    HIDDEN_DIM,
    FLOW_BLOCKS,
    FLOW_HIDDEN_SIZE,
    FLOW_INTERNAL_LAYERS,
    FIXED_HYPERBOLIC_RADIUS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    MAX_GRAD_NORM,
    NUM_WORKERS,
    SEED,
)


# ONE MODEL SMOKE TEST
def test_model(
    model_key,
    configuration,
    x,
    device,
):
    """
    Verify one architecture with:
        1. Model construction
        2. Forward pass
        3. ELBO calculation
        4. Backward pass
        5. Gradient validation and clipping
        6. Optimizer step
        7. Deterministic latent extraction
    """
    model_type = configuration["model_type"]
    flow_model = configuration["flow_model"]
    print("\n" + "=" * 70)
    print("TESTING:", model_key)
    print("=" * 70)
    set_seed(SEED)

    # BUILD MODEL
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
    model = model.to(device)
    if model_type == "hyperbolic" and flow_model is not None:
        model.flow_model.radius = model.radius
    if flow_model == "TangentRealNVP":
        initialize_tangent_realnvp_identity(model)
    model.train()
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    print("Model type:", model_type)
    print("Flow:", flow_model)
    print("Parameters:", parameter_count)

    # OPTIMIZER
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # FORWARD AND BACKWARD PASSES
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = negative_elbo(
        model,
        x,
    )
    if loss.ndim != 0:
        raise RuntimeError(
            "{}: expected scalar loss, got shape {}.".format(
                model_key,
                tuple(loss.shape),
            )
        )
    if not torch.isfinite(loss):
        raise FloatingPointError(
            "{}: non-finite loss.".format(model_key)
        )
    loss.backward()

    # VALIDATE GRADIENTS
    gradient_square_sum = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )
    gradient_count = 0
    bad_gradients = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        gradient_count += 1
        if not torch.isfinite(parameter.grad).all():
            bad_gradients.append(name)
            continue
        gradient_square_sum += (
            parameter.grad.detach()
            .double()
            .pow(2)
            .sum()
        )
    if bad_gradients:
        raise FloatingPointError(
            "{}: non-finite gradients in {}".format(
                model_key,
                bad_gradients,
            )
        )
    if gradient_count == 0:
        raise RuntimeError(
            "{}: no gradients were produced.".format(model_key)
        )
    gradient_norm = torch.sqrt(
        gradient_square_sum
    ).item()
    if not math.isfinite(gradient_norm):
        raise FloatingPointError(
            "{}: invalid gradient norm.".format(model_key)
        )
    if gradient_norm == 0.0:
        raise RuntimeError(
            "{}: all gradients are zero.".format(model_key)
        )

    # GRADIENT CLIPPING
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=MAX_GRAD_NORM,
    )

    # OPTIMIZER STEP
    optimizer.step()
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(
                "{}: non-finite parameter after optimizer "
                "step: {}".format(model_key, name)
            )
    print("\nELBO metrics:")
    for name, value in metrics.items():
        if torch.is_tensor(value):
            value = value.detach().cpu().item()
        print("{}: {:.6f}".format(name, float(value)))
    print("Gradient norm before clipping: {:.6f}".format(gradient_norm))
    print("Gradient clipping: OK")
    print("Forward/backward/optimizer: OK")

    # DETERMINISTIC REPRESENTATION EXTRACTION
    model.eval()
    with torch.no_grad():
        z = encode_raw(
            model,
            x,
        )
    expected_shape = (
        x.shape[0],
        LATENT_DIM,
    )
    if tuple(z.shape) != expected_shape:
        raise RuntimeError(
            "{}: expected latent shape {}, got {}".format(
                model_key,
                expected_shape,
                tuple(z.shape),
            )
        )
    if not torch.isfinite(z).all():
        raise FloatingPointError(
            "{}: non-finite latent representations.".format(
                model_key
            )
        )
    print("Latent shape:", tuple(z.shape))
    print("Latent min:", z.min().item())
    print("Latent max:", z.max().item())
    print("Representation extraction: OK")
    print("\nRESULT: PASSED")

    # CLEANUP
    del model
    del optimizer
    del z
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

# MAIN
def main():
    parser = argparse.ArgumentParser(
        description="Smoke-test all four TCGA VAE architectures."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution.",
    )
    parser.add_argument(
        "--model",
        choices=["all"] + list(MODEL_CONFIGS.keys()),
        default="all",
        help="Test all models or one specific architecture.",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.cpu:
        device = torch.device("cpu")
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    print("Device:", device)
    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(device),
        )

    # TCGA BATCH LOAD
    print("\nLoading TCGA data...")
    loaders, datasets, metadata = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS,
    )
    pretrain_loader = loaders["pretrain"]
    x, y = next(iter(pretrain_loader))
    x = x.to(
        device=device,
        dtype=torch.float32,
    )
    if x.ndim != 2:
        raise ValueError(
            "Expected a 2D expression batch, got {}".format(
                tuple(x.shape)
            )
        )
    if x.shape[1] != INPUT_DIM:
        raise ValueError(
            "Expected {} input features, got {}.".format(
                INPUT_DIM,
                x.shape[1],
            )
        )
    if not torch.isfinite(x).all():
        raise FloatingPointError(
            "Input batch contains non-finite values."
        )
    print("Input shape:", tuple(x.shape))
    print("Input dtype:", x.dtype)
    print("\nDataset partitions:")
    for name, dataset in datasets.items():
        print(
            "  {:10s}: {:5d} samples".format(
                name,
                len(dataset),
            )
        )
    print("Metadata rows:", len(metadata))

    # MODEL SELECT
    if args.model == "all":
        selected_models = MODEL_CONFIGS
    else:
        selected_models = {
            args.model: MODEL_CONFIGS[args.model]
        }

    # TEST CONFIGURATIONS
    for model_key, configuration in selected_models.items():

        test_model(
            model_key=model_key,
            configuration=configuration,
            x=x,
            device=device,
        )
    print("\n" + "=" * 70)
    if args.model == "all":
        print("ALL FOUR MODEL CONFIGURATIONS PASSED")
    else:
        print("{} PASSED".format(args.model))
    print("=" * 70)

if __name__ == "__main__":
    main()