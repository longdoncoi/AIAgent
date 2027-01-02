"""Analytic VRAM, trainable parameter, and storage estimator for all PEFT methods."""

from __future__ import annotations

import math

from src.agentic.PEFT.catalog import get_method_metadata
from src.agentic.PEFT.schemas import (
    AdaLoRAConfigSpec,
    BOFTConfigSpec,
    CorDAConfigSpec,
    DoRAConfigSpec,
    EstimateRequest,
    EstimateResponse,
    EVAConfigSpec,
    FourierFTConfigSpec,
    IA3ConfigSpec,
    LnTuningConfigSpec,
    LoftQConfigSpec,
    LoHaConfigSpec,
    LoKrConfigSpec,
    LoRAConfigSpec,
    MiSSConfigSpec,
    OFTConfigSpec,
    PEFTMethod,
    PEFTMethodConfig,
    PiSSAConfigSpec,
    PolyConfigSpec,
    PrecisionDtype,
    PrefixTuningConfigSpec,
    PromptTuningConfigSpec,
    PTuningConfigSpec,
    QLoRAConfigSpec,
    QuantizationConfig,
    RandLoRAConfigSpec,
    RoAdConfigSpec,
    RSLoRAConfigSpec,
    VBLoRAConfigSpec,
    VeRAConfigSpec,
    XLoRAConfigSpec,
)

_BYTES_PER_PARAM: dict[PrecisionDtype, float] = {
    PrecisionDtype.BF16: 2.0,
    PrecisionDtype.FP16: 2.0,
    PrecisionDtype.FP32: 4.0,
}


def _target_layer_count(cfg: PEFTMethodConfig, num_layers: int) -> tuple[int, float]:
    """Return (number_of_adapted_modules_per_layer, average_dim_multiplier)."""
    layers = num_layers
    targets = getattr(cfg, "target_modules", None)
    if targets == "all-linear":
        return 7 * layers, 1.5
    if isinstance(targets, list) and targets:
        return len(targets) * layers, 1.25
    # Default LLM attention projections (q, k, v, o)
    return 4 * layers, 1.0


def _quant_bytes_per_param(quant: QuantizationConfig | None, precision: PrecisionDtype) -> float:
    if quant is None:
        return _BYTES_PER_PARAM[precision]
    if quant.bits == 4:
        # 4-bit NF4/FP4 + double quantization metadata (~0.06 bytes/param)
        return 0.5 + (0.06 if quant.double_quant else 0.125)
    return 1.0 + 0.08


def _estimate_trainable_params(
    cfg: PEFTMethodConfig,
    hidden: int,
    num_layers: int,
) -> int:
    num_modules, dim_mult = _target_layer_count(cfg, num_layers)
    d = hidden
    d_eff = int(hidden * dim_mult)

    if isinstance(
        cfg,
        (
            LoRAConfigSpec,
            QLoRAConfigSpec,
            DoRAConfigSpec,
            RSLoRAConfigSpec,
            PiSSAConfigSpec,
            LoftQConfigSpec,
            EVAConfigSpec,
            CorDAConfigSpec,
        ),
    ):
        params = num_modules * cfg.r * (d + d_eff)
        if isinstance(cfg, DoRAConfigSpec) or getattr(cfg, "use_dora", False):
            params += num_modules * d_eff
        return params

    if isinstance(cfg, AdaLoRAConfigSpec):
        # SVD triplets: E (r), P (d_out x r), Q (r x d_in)
        return num_modules * (cfg.init_r * (d + d_eff) + cfg.init_r)

    if isinstance(cfg, LoHaConfigSpec):
        return num_modules * 2 * cfg.r * (d + d_eff)

    if isinstance(cfg, LoKrConfigSpec):
        factor = max(2, int(math.sqrt(d)))
        return num_modules * (factor * factor + cfg.r * (d // factor + d_eff // factor))

    if isinstance(cfg, VeRAConfigSpec):
        # Frozen shared matrices; only vectors d (d_out) and b (r) trained per module
        return num_modules * (d_eff + cfg.r)

    if isinstance(cfg, RandLoRAConfigSpec):
        return num_modules * (cfg.r * 2 + d_eff)

    if isinstance(cfg, VBLoRAConfigSpec):
        bank = cfg.num_vectors * cfg.vector_length
        # Vector bank + compact per-module logits
        n_tiles = max(1, (cfg.r * (d + d_eff)) // max(1, cfg.vector_length))
        return bank + num_modules * n_tiles * cfg.topk

    if isinstance(cfg, MiSSConfigSpec):
        if cfg.init_weights == "mini" and cfg.mini_r is not None:
            return num_modules * (d * cfg.r + cfg.mini_r * d_eff)
        return num_modules * d * cfg.r

    if isinstance(cfg, FourierFTConfigSpec):
        return num_modules * cfg.n_frequency

    if isinstance(cfg, RoAdConfigSpec):
        mult = {"road_1": 1, "road_2": 2, "road_4": 4}[cfg.variant]
        return num_modules * mult * d_eff

    if isinstance(cfg, OFTConfigSpec):
        block = cfg.oft_block_size if cfg.oft_block_size > 0 else max(1, d_eff // max(1, cfg.r))
        n_blocks = max(1, d_eff // block)
        per_mod = block * block if cfg.block_share else n_blocks * block * block
        return num_modules * per_mod

    if isinstance(cfg, BOFTConfigSpec):
        block = cfg.boft_block_size if cfg.boft_block_size > 0 else max(1, d_eff // max(1, cfg.boft_block_num))
        n_blocks = max(1, d_eff // block)
        return num_modules * cfg.boft_n_butterfly_factor * n_blocks * block * block

    if isinstance(cfg, IA3ConfigSpec):
        return num_modules * d_eff

    if isinstance(cfg, LnTuningConfigSpec):
        return 2 * num_layers * d

    if isinstance(cfg, PromptTuningConfigSpec):
        return cfg.num_virtual_tokens * (cfg.token_dim or d)

    if isinstance(cfg, PrefixTuningConfigSpec):
        base = cfg.num_virtual_tokens * num_layers * 2 * (cfg.token_dim or d)
        if cfg.prefix_projection:
            h = cfg.encoder_hidden_size or d
            base += (cfg.token_dim or d) * h + h * num_layers * 2 * d
        return base

    if isinstance(cfg, PTuningConfigSpec):
        h = cfg.encoder_hidden_size
        return cfg.num_virtual_tokens * d + 2 * cfg.encoder_num_layers * h * d

    if isinstance(cfg, PolyConfigSpec):
        return num_modules * cfg.n_skills * cfg.r * (d + d_eff) + num_modules * cfg.n_tasks * cfg.n_skills

    if isinstance(cfg, XLoRAConfigSpec):
        # Trains gating classifier MLP over existing adapters (plus optional adapters)
        n_adapters = len(cfg.adapters)
        gate = cfg.hidden_size * cfg.xlora_size + max(0, cfg.xlora_depth - 1) * cfg.xlora_size * cfg.xlora_size
        gate += cfg.xlora_size * n_adapters * num_layers
        return gate

    return num_modules * 16 * (d + d_eff)


def _optimizer_bytes_per_trainable_param(optimizer_name: str) -> float:
    if optimizer_name in {"paged_adamw_8bit", "adamw_bnb_8bit"}:
        return 2.0
    if optimizer_name == "adafactor":
        return 4.0
    if optimizer_name == "sgd":
        return 4.0
    # Standard / fused / paged 32-bit AdamW keeps fp32 master + m + v
    return 12.0


def estimate_resources(req: EstimateRequest) -> EstimateResponse:
    """Compute analytic VRAM/parameter/disk estimates and engineering advisories."""
    hp = req.hyperparams
    cfg = req.peft_config
    method = cfg.method
    meta = get_method_metadata(method)

    total_params = int(req.model_params_billions * 1_000_000_000)
    trainable_params = _estimate_trainable_params(cfg, req.hidden_size, req.num_layers)
    trainable_ratio = (trainable_params / max(1, total_params)) * 100.0

    quant: QuantizationConfig | None = getattr(cfg, "quantization", None)
    if isinstance(cfg, QLoRAConfigSpec):
        quant = cfg.quantization
    base_bytes = total_params * _quant_bytes_per_param(quant, hp.precision)

    # Trainable adapter parameters are stored in fp32 master or target precision
    adapter_bytes = trainable_params * _BYTES_PER_PARAM[hp.precision]
    grad_bytes = trainable_params * 4.0
    opt_bytes = trainable_params * _optimizer_bytes_per_trainable_param(hp.optimizer)

    # Activation memory heuristic per micro-batch (scales with batch, seq_len, hidden, layers)
    bsz = hp.per_device_train_batch_size
    seq = hp.max_seq_length
    hidden = req.hidden_size
    n_layers = req.num_layers
    bytes_act = _BYTES_PER_PARAM[hp.precision]
    if hp.gradient_checkpointing:
        # Checkpointing keeps ~2 tensors/layer + output logits buffer
        act_bytes = bsz * seq * hidden * n_layers * bytes_act * 2.0
    else:
        act_bytes = bsz * seq * hidden * n_layers * bytes_act * (12.0 + req.num_attention_heads * seq / max(1, hidden))
    logits_bytes = bsz * seq * req.vocab_size * 4.0
    act_bytes += logits_bytes

    # CUDA kernels, fragmentation, KV/NCCL buffers
    overhead_gb = 1.5 + (0.08 * (base_bytes / (1024**3)))

    gib = 1024**3
    base_gb = base_bytes / gib
    adapter_gb = adapter_bytes / gib
    opt_gb = opt_bytes / gib
    grad_gb = grad_bytes / gib
    act_gb = act_bytes / gib
    total_gb = base_gb + adapter_gb + opt_gb + grad_gb + act_gb + overhead_gb
    disk_mb = (trainable_params * _BYTES_PER_PARAM[hp.precision]) / (1024**2)

    fits = total_gb <= req.gpu_vram_gb * 0.92
    warnings: list[str] = []
    recommendations: list[str] = []

    if quant is not None and not meta.supports_quantized_base:
        warnings.append(f"Method '{method.value}' does not officially support quantized base weights.")
    if not fits:
        warnings.append(
            f"Estimated VRAM ({total_gb:.2f} GB) exceeds 92% safety budget of {req.gpu_vram_gb:.1f} GB GPU."
        )
        if quant is None and meta.supports_quantized_base:
            recommendations.append("Switch to 4-bit NF4 QLoRA or enable quantization to cut base VRAM ~4x.")
        if not hp.gradient_checkpointing:
            recommendations.append("Enable gradient_checkpointing=True to reduce activation memory.")
        if hp.optimizer not in {"paged_adamw_8bit", "adamw_bnb_8bit", "adafactor"}:
            recommendations.append("Use optimizer='paged_adamw_8bit' to shrink optimizer state memory.")
        if bsz > 1:
            recommendations.append(
                f"Reduce per_device_train_batch_size from {bsz} to 1 and increase gradient_accumulation_steps."
            )
    if hp.precision == PrecisionDtype.FP32 and req.gpu_vram_gb <= 48.0:
        recommendations.append("Prefer bf16 (Ampere+/Hopper) or fp16 mixed precision instead of fp32.")
    if method == PEFTMethod.VERA and hp.learning_rate < 5e-3:
        recommendations.append("VeRA typically needs a higher learning rate (1e-2 to 5e-2) than LoRA.")
    if method == PEFTMethod.FOURIERFT and hp.learning_rate < 5e-3:
        recommendations.append("FourierFT typically needs a higher learning rate (1e-2 to 5e-2) than LoRA.")
    if method == PEFTMethod.ADALORA and isinstance(cfg, AdaLoRAConfigSpec) and cfg.total_step is None:
        warnings.append("AdaLoRA works best with explicit total_step matching the training schedule.")

    return EstimateResponse(
        method=method,
        total_params=total_params,
        trainable_params=trainable_params,
        trainable_ratio_percent=round(trainable_ratio, 4),
        base_weights_vram_gb=round(base_gb, 3),
        adapter_vram_gb=round(adapter_gb, 4),
        optimizer_vram_gb=round(opt_gb, 4),
        gradients_vram_gb=round(grad_gb, 4),
        activations_vram_gb=round(act_gb, 3),
        overhead_vram_gb=round(overhead_gb, 3),
        estimated_total_vram_gb=round(total_gb, 3),
        adapter_disk_mb=round(disk_mb, 3),
        fits_target_gpu=fits,
        warnings=warnings,
        recommendations=recommendations,
    )
