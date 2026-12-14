import torch
from utils.math_ops import clamp, expand_proj_dims
from utils.hyperbolics import exp_map_mu0, inverse_exp_map_mu0

RUNTIME_FLOW_BUFFERS = {
    "flow_model.base_dist_mean",
    "flow_model.base_dist_var",
}
MAX_CLAMP_NORM = 40

# INTERNAL VALIDATION
def validate_input(model, x):
    model_type = getattr(model, "type", None)
    if model_type not in ("euclidean", "hyperbolic"):
        raise ValueError(
            "Unsupported model type: {}".format(model_type)
        )
    if x.ndim != 2:
        raise ValueError(
            "Expected a 2D input tensor, got shape {}".format(
                tuple(x.shape)
            )
        )
    if not torch.is_floating_point(x):
        raise TypeError("Model input must be a floating-point tensor.")
    if not torch.isfinite(x).all():
        raise FloatingPointError("Input contains non-finite values.")
    return model_type

# DECODER INPUT REPRESENTATION
def encode_decoder_input(model, x):
    """
    Calculate the deterministic latent representation in exactly
    the coordinate space expected by the VAE decoder.
    Euclidean VAE:
        posterior mean
    Euclidean + RealNVP:
        RealNVP.inverse(posterior mean)
    Hyperbolic VAE:
        inverse_exp_map_mu0(exp_map_mu0(posterior mean))
    Hyperbolic + TangentRealNVP:
        inverse_exp_map_mu0(
            TangentRealNVP.inverse(
                exp_map_mu0(posterior mean)
            )
        )
    Returns:
        Euclidean: (batch_size, latent_dim)
        Hyperbolic: (batch_size, latent_dim + 1)
    For hyperbolic models, the returned tensor is a tangent-space
    representation with a zero time coordinate. This is the
    representation consumed by the original hyperbolic decoder.
    The caller should put the model in evaluation mode before
    calling this function.
    """
    model_type = validate_input(model, x)
    hidden = model.encoder(x)
    mu = model.fc_mean(hidden)

    # Euclidean
    if model_type == "euclidean":
        z = mu
        if model.flow_model is not None:
            z, _ = model.flow_model.inverse(z)
        return validate_decoder_input(model, z)

    # Hyperbolic
    mu = clamp(
        mu,
        min=-MAX_CLAMP_NORM,
        max=MAX_CLAMP_NORM,
    )
    mu_h = exp_map_mu0(
        expand_proj_dims(mu),
        model.radius,
    )

    # Match the clamp applied to sampled hyperboloid latents
    # in the original VAE forward pass.
    mu_h = clamp(
        mu_h,
        min=-MAX_CLAMP_NORM,
        max=MAX_CLAMP_NORM,
    )
    z_h = mu_h
    if model.flow_model is not None:
        model.flow_model.radius = model.radius
        z_h, _ = model.flow_model.inverse(z_h)
        z_h = clamp(
            z_h,
            min=-MAX_CLAMP_NORM,
            max=MAX_CLAMP_NORM,
        )

    # Map the final hyperboloid point back into tangent coordinates.
    z_decoder = inverse_exp_map_mu0(
        z_h,
        model.radius,
    )
    return validate_decoder_input(model, z_decoder)

def validate_decoder_input(model, z):
    expected_dim = model.z_dim
    if model.type == "hyperbolic":
        expected_dim += 1
    if z.ndim != 2:
        raise RuntimeError(
            "Expected a 2D decoder input, got shape {}".format(
                tuple(z.shape)
            )
        )
    if z.shape[1] != expected_dim:
        raise RuntimeError(
            "Unexpected decoder input dimension: expected {}, got {}"
            .format(expected_dim, z.shape[1])
        )
    if not torch.isfinite(z).all():
        raise FloatingPointError(
            "Non-finite decoder input detected."
        )
    return z

# CLASSIFICATION REPRESENTATION
def encode_raw(model, x):
    """
    Extract deterministic representations for downstream classification.
    Both geometries produce vectors of shape:
        (batch_size, latent_dim)
    Hyperbolic models first produce the actual decoder input,
    which has latent_dim + 1 dimensions. Its zero time coordinate
    is removed for classification.
    """
    z = encode_decoder_input(model, x)
    if model.type == "hyperbolic":
        z = z[..., 1:]
    if z.shape[1] != model.z_dim:
        raise RuntimeError(
            "Unexpected latent dimension: expected {}, got {}".format(
                model.z_dim,
                z.shape[1],
            )
        )
    return z

# LATENT NORMALIZATION
def normalize_latents(z, latent_mean, latent_std):
    """
    Standardize latent representations using previously calculated
    training-set statistics.
    """
    if latent_mean.shape != latent_std.shape:
        raise ValueError(
            "latent_mean and latent_std have different shapes."
        )
    if z.shape[-1] != latent_mean.shape[-1]:
        raise ValueError(
            "Latent dimension mismatch: {} vs {}".format(
                z.shape[-1],
                latent_mean.shape[-1],
            )
        )
    latent_mean = latent_mean.to(
        device=z.device,
        dtype=z.dtype,
    )
    latent_std = latent_std.to(
        device=z.device,
        dtype=z.dtype,
    )
    if not torch.isfinite(latent_mean).all():
        raise FloatingPointError("Non-finite latent mean.")
    if not torch.isfinite(latent_std).all():
        raise FloatingPointError("Non-finite latent standard deviation.")
    if torch.any(latent_std <= 0):
        raise ValueError("Latent standard deviations must be positive.")
    normalized = (z - latent_mean) / latent_std
    if not torch.isfinite(normalized).all():
        raise FloatingPointError(
            "Non-finite normalized latent representations."
        )
    return normalized

def encode(model, x, latent_mean, latent_std):
    """
    Extract and standardize deterministic representations.
    """
    z = encode_raw(model, x)
    return normalize_latents(
        z,
        latent_mean,
        latent_std,
    )

# LATENT STATISTICS
def calculate_latent_statistics(model, loader, device):
    """
    Calculate latent mean and standard deviation from a dataset.
    IMPORTANT:
        Call this only with the supervised training subset.
        Never use validation or test samples.
    """
    model.eval()
    latent_batches = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(
                device,
                non_blocking=True,
            )
            z = encode_raw(model, x)
            latent_batches.append(
                z.detach().cpu()
            )
    if not latent_batches:
        raise RuntimeError(
            "Cannot calculate latent statistics from an empty loader."
        )
    latents = torch.cat(
        latent_batches,
        dim=0,
    )
    latent_mean = latents.mean(dim=0)
    latent_std = latents.std(
        dim=0,
        unbiased=False,
    )
    latent_std = latent_std.clamp_min(1e-6)
    print("\nLatent normalization:")
    print("Number of samples:", len(latents))
    print("Mean shape:", tuple(latent_mean.shape))
    print(
        "Std range:",
        latent_std.min().item(),
        latent_std.max().item(),
    )
    return (
        latent_mean.to(device),
        latent_std.to(device),
    )