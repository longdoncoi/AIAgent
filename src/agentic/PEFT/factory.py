"""Real HuggingFace PEFT / Transformers / BitsAndBytes configuration factory.

All heavy ML dependencies (`torch`, `transformers`, `peft`, `bitsandbytes`, `trl`)
are imported lazily so validation, estimation, catalog, and control-plane endpoints
run instantaneously on lightweight CPU hosts.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from src.agentic.PEFT.catalog import get_method_metadata
from src.agentic.PEFT.config import TrainingSettings
from src.agentic.PEFT.errors import PEFTCapabilityError, PEFTValidationError
from src.agentic.PEFT.schemas import (
    AdaLoRAConfigSpec,
    BOFTConfigSpec,
    CorDAConfigSpec,
    DoRAConfigSpec,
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
    OptimizerHyperparams,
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
    TaskKind,
    TrainingObjective,
    VBLoRAConfigSpec,
    VeRAConfigSpec,
    XLoRAConfigSpec,
)


def probe_ml_runtime() -> dict[str, bool]:
    """Return availability flags for optional ML runtime packages."""
    packages = ("torch", "transformers", "peft", "trl", "accelerate", "bitsandbytes", "safetensors", "datasets")
    return {name: importlib.util.find_spec(name) is not None for name in packages}


def require_packages(*names: str) -> None:
    missing = [n for n in names if importlib.util.find_spec(n) is None]
    if missing:
        raise PEFTCapabilityError(
            f"Missing required ML packages: {', '.join(missing)}. "
            "Install training extras via `pip install '.[train,qlora]'`.",
            missing_packages=missing,
        )


def validate_config_compatibility(
    cfg: PEFTMethodConfig,
    *,
    objective: TrainingObjective,
    task_type: TaskKind,
    hyperparams: OptimizerHyperparams,
    limits: TrainingSettings,
) -> list[str]:
    """Validate PEFT config against repository limits and library constraints."""
    warnings: list[str] = []
    meta = get_method_metadata(cfg.method)

    rank = getattr(cfg, "r", None) or getattr(cfg, "init_r", None)
    if isinstance(rank, int) and rank > limits.max_lora_rank:
        raise PEFTValidationError(
            f"Requested rank {rank} exceeds service limit {limits.max_lora_rank}.",
            field="peft_config.r",
        )
    if hyperparams.max_seq_length > limits.max_seq_length:
        raise PEFTValidationError(
            f"max_seq_length {hyperparams.max_seq_length} exceeds service limit {limits.max_seq_length}.",
            field="hyperparams.max_seq_length",
        )
    if hyperparams.num_train_epochs > limits.max_epochs_limit:
        raise PEFTValidationError(
            f"num_train_epochs {hyperparams.num_train_epochs} exceeds service limit {limits.max_epochs_limit}.",
            field="hyperparams.num_train_epochs",
        )
    if hyperparams.max_steps > limits.max_steps_limit:
        raise PEFTValidationError(
            f"max_steps {hyperparams.max_steps} exceeds service limit {limits.max_steps_limit}.",
            field="hyperparams.max_steps",
        )

    quant: QuantizationConfig | None = getattr(cfg, "quantization", None)
    if quant is not None and not meta.supports_quantized_base:
        raise PEFTValidationError(
            f"Method '{cfg.method.value}' cannot be combined with BitsAndBytes quantization.",
            method=cfg.method.value,
        )

    if (
        objective
        in {TrainingObjective.DPO, TrainingObjective.ORPO, TrainingObjective.KTO, TrainingObjective.GRPO}
        and task_type != TaskKind.CAUSAL_LM
    ):
        raise PEFTValidationError(
            f"Objective '{objective.value}' requires task_type=CAUSAL_LM.",
            objective=objective.value,
            task_type=task_type.value,
        )
    if objective == TrainingObjective.CLASSIFICATION and task_type not in {TaskKind.SEQ_CLS, TaskKind.TOKEN_CLS}:
        raise PEFTValidationError(
            "Objective 'classification' requires task_type SEQ_CLS or TOKEN_CLS.",
            task_type=task_type.value,
        )
    if objective == TrainingObjective.SEQ2SEQ and task_type != TaskKind.SEQ_2_SEQ_LM:
        raise PEFTValidationError(
            "Objective 'seq2seq' requires task_type=SEQ_2_SEQ_LM.",
            task_type=task_type.value,
        )
    if cfg.method == PEFTMethod.PISSA and cfg.fast_svd_niter == 0:
        warnings.append("PiSSA with exact SVD (fast_svd_niter=0) can be slow on large models.")
    if isinstance(cfg, LoRAConfigSpec) and cfg.init_lora_weights in {"eva", "corda", "loftq"}:
        raise PEFTValidationError(
            f"Use dedicated method='{cfg.init_lora_weights}' instead of method='lora' with init_lora_weights='{cfg.init_lora_weights}'.",
            field="peft_config.init_lora_weights",
        )
    if cfg.method == PEFTMethod.ROAD and (
        cfg.exclude_modules is not None
        or cfg.layers_to_transform is not None
        or cfg.layers_pattern is not None
    ):
        raise PEFTValidationError(
            "RoadConfig does not support exclude_modules, layers_to_transform, or layers_pattern.",
            method=cfg.method.value,
        )
    if cfg.method in {PEFTMethod.POLY, PEFTMethod.LNTUNING} and (
        cfg.layers_to_transform is not None or cfg.layers_pattern is not None
    ):
        raise PEFTValidationError(
            f"{meta.peft_config_class} does not support layers_to_transform or layers_pattern.",
            method=cfg.method.value,
        )
    if isinstance(cfg, AdaLoRAConfigSpec) and cfg.total_step is not None and (cfg.tinit + cfg.tfinal >= cfg.total_step):
        warnings.append(
            f"AdaLoRA tinit ({cfg.tinit}) + tfinal ({cfg.tfinal}) >= total_step ({cfg.total_step}); adjust schedule for proper rank pruning."
        )
    if cfg.method == PEFTMethod.POLY:
        warnings.append("Ensure dataset batches include 'task_ids' for Polytropon routing.")
    if cfg.method == PEFTMethod.CORDA:
        warnings.append("CorDA requires calibration preprocessing prior to training.")
    if cfg.method == PEFTMethod.EVA:
        warnings.append("EVA requires activation covariance collection before training starts.")
    if cfg.method == PEFTMethod.XLORA and objective != TrainingObjective.SFT:
        warnings.append("xLoRA gating is typically trained with SFT objective.")
    return warnings


def resolve_torch_dtype(precision: PrecisionDtype) -> Any:
    require_packages("torch")
    import torch

    return {
        PrecisionDtype.BF16: torch.bfloat16,
        PrecisionDtype.FP16: torch.float16,
        PrecisionDtype.FP32: torch.float32,
    }[precision]


def build_bnb_config(quant: QuantizationConfig) -> Any:
    """Build a HuggingFace `BitsAndBytesConfig` for QLoRA / 4-bit / 8-bit training."""
    require_packages("torch", "transformers", "bitsandbytes")
    from transformers import BitsAndBytesConfig

    compute_dtype = resolve_torch_dtype(quant.compute_dtype)
    if quant.bits == 4:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant.quant_type,
            bnb_4bit_use_double_quant=quant.double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_storage=resolve_torch_dtype(quant.quant_storage_dtype),
        )
    return BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=quant.llm_int8_threshold,
    )


def _common_adapter_kwargs(
    cfg: Any,
    task_type: Any,
    *,
    allow_exclude: bool = True,
    allow_layers: bool = True,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"task_type": task_type, "inference_mode": cfg.inference_mode}
    attrs = ["target_modules", "modules_to_save"]
    if allow_exclude:
        attrs.append("exclude_modules")
    if allow_layers:
        attrs.extend(["layers_to_transform", "layers_pattern"])
    for attr in attrs:
        val = getattr(cfg, attr, None)
        if val is not None:
            kwargs[attr] = val
    return kwargs


def build_peft_config(
    cfg: PEFTMethodConfig,
    *,
    task_type: TaskKind,
    base_model: str | None = None,
    total_steps: int | None = None,
) -> Any:
    """Instantiate the real HuggingFace `peft.*Config` object for any supported method."""
    require_packages("peft")
    import peft

    hf_task = getattr(peft.TaskType, task_type.value)

    if isinstance(cfg, LoRAConfigSpec):
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            fan_in_fan_out=cfg.fan_in_fan_out,
            use_rslora=cfg.use_rslora,
            use_dora=cfg.use_dora,
            use_qalora=cfg.use_qalora,
            qalora_group_size=cfg.qalora_group_size,
            alpha_pattern=cfg.alpha_pattern,
            rank_pattern=cfg.rank_pattern,
            init_lora_weights=cfg.init_lora_weights,
        )

    if isinstance(cfg, QLoRAConfigSpec):
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            fan_in_fan_out=cfg.fan_in_fan_out,
            use_rslora=cfg.use_rslora,
            use_dora=cfg.use_dora,
        )

    if isinstance(cfg, DoRAConfigSpec):
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            use_dora=True,
            use_rslora=cfg.use_rslora,
        )

    if isinstance(cfg, RSLoRAConfigSpec):
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            use_rslora=True,
            use_dora=cfg.use_dora,
        )

    if isinstance(cfg, PiSSAConfigSpec):
        init_mode: str = "pissa" if cfg.fast_svd_niter == 0 else f"pissa_niter_{cfg.fast_svd_niter}"
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            use_rslora=cfg.use_rslora,
            init_lora_weights=init_mode,
        )

    if isinstance(cfg, LoftQConfigSpec):
        loftq_cfg = peft.LoftQConfig(loftq_bits=cfg.loftq_bits, loftq_iter=cfg.loftq_iter)
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            init_lora_weights="loftq",
            loftq_config=loftq_cfg,
        )

    if isinstance(cfg, EVAConfigSpec):
        eva_cfg = peft.EvaConfig(
            rho=cfg.rho,
            tau=cfg.tau,
            use_label_mask=cfg.use_label_mask,
            whiten=cfg.whiten,
            adjust_scaling_factors=cfg.adjust_scaling_factors,
        )
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            init_lora_weights="eva",
            eva_config=eva_cfg,
        )

    if isinstance(cfg, CorDAConfigSpec):
        corda_cfg = peft.CordaConfig(corda_method=cfg.corda_method)
        return peft.LoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias=cfg.bias,
            use_rslora=cfg.use_rslora,
            init_lora_weights="corda",
            corda_config=corda_cfg,
        )

    if isinstance(cfg, AdaLoRAConfigSpec):
        return peft.AdaLoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            init_r=cfg.init_r,
            target_r=cfg.target_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            tinit=cfg.tinit,
            tfinal=cfg.tfinal,
            deltaT=cfg.deltaT,
            beta1=cfg.beta1,
            beta2=cfg.beta2,
            orth_reg_weight=cfg.orth_reg_weight,
            total_step=cfg.total_step or total_steps,
            bias=cfg.bias,
        )

    if isinstance(cfg, LoHaConfigSpec):
        return peft.LoHaConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            alpha=cfg.alpha,
            rank_dropout=cfg.rank_dropout,
            module_dropout=cfg.module_dropout,
            use_effective_conv2d=cfg.use_effective_conv2d,
            init_weights=cfg.init_weights,
        )

    if isinstance(cfg, LoKrConfigSpec):
        return peft.LoKrConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            alpha=cfg.alpha,
            rank_dropout=cfg.rank_dropout,
            module_dropout=cfg.module_dropout,
            decompose_both=cfg.decompose_both,
            decompose_factor=cfg.decompose_factor,
            use_effective_conv2d=cfg.use_effective_conv2d,
            init_weights=cfg.init_weights,
        )

    if isinstance(cfg, VeRAConfigSpec):
        return peft.VeraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            vera_dropout=cfg.vera_dropout,
            d_initial=cfg.d_initial,
            projection_prng_key=cfg.projection_prng_key,
            save_projection=cfg.save_projection,
            bias=cfg.bias,
        )

    if isinstance(cfg, RandLoRAConfigSpec):
        return peft.RandLoraConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            randlora_alpha=cfg.randlora_alpha,
            randlora_dropout=cfg.randlora_dropout,
            fan_in_fan_out=cfg.fan_in_fan_out,
            save_projection=cfg.save_projection,
            bias=cfg.bias,
        )

    if isinstance(cfg, VBLoRAConfigSpec):
        return peft.VBLoRAConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            num_vectors=cfg.num_vectors,
            vector_length=cfg.vector_length,
            topk=cfg.topk,
            vblora_dropout=cfg.vblora_dropout,
            bias=cfg.bias,
        )

    if isinstance(cfg, MiSSConfigSpec):
        kwargs = {
            **_common_adapter_kwargs(cfg, hf_task),
            "r": cfg.r,
            "init_weights": cfg.init_weights,
            "bias": cfg.bias,
        }
        if cfg.mini_r is not None:
            kwargs["mini_r"] = cfg.mini_r
        return peft.MissConfig(**kwargs)

    if isinstance(cfg, FourierFTConfigSpec):
        return peft.FourierFTConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            n_frequency=cfg.n_frequency,
            scaling=cfg.scaling,
            random_loc_seed=cfg.random_loc_seed,
            bias=cfg.bias,
        )

    if isinstance(cfg, RoAdConfigSpec):
        return peft.RoadConfig(
            **_common_adapter_kwargs(cfg, hf_task, allow_exclude=False, allow_layers=False),
            variant=cfg.variant,
            group_size=cfg.group_size,
            init_weights=cfg.init_weights,
        )

    if isinstance(cfg, OFTConfigSpec):
        return peft.OFTConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            r=cfg.r,
            oft_block_size=cfg.oft_block_size,
            module_dropout=cfg.module_dropout,
            coft=cfg.coft,
            eps=cfg.eps,
            block_share=cfg.block_share,
            use_cayley_neumann=cfg.use_cayley_neumann,
            num_cayley_neumann_terms=cfg.num_cayley_neumann_terms,
            bias=cfg.bias,
        )

    if isinstance(cfg, BOFTConfigSpec):
        return peft.BOFTConfig(
            **_common_adapter_kwargs(cfg, hf_task),
            boft_block_size=cfg.boft_block_size,
            boft_block_num=cfg.boft_block_num,
            boft_n_butterfly_factor=cfg.boft_n_butterfly_factor,
            module_dropout=cfg.module_dropout,
            bias=cfg.bias,
        )

    if isinstance(cfg, IA3ConfigSpec):
        kwargs = {
            **_common_adapter_kwargs(cfg, hf_task),
            "fan_in_fan_out": cfg.fan_in_fan_out,
            "init_ia3_weights": cfg.init_ia3_weights,
        }
        if cfg.feedforward_modules is not None:
            kwargs["feedforward_modules"] = cfg.feedforward_modules
        return peft.IA3Config(**kwargs)

    if isinstance(cfg, LnTuningConfigSpec):
        return peft.LNTuningConfig(**_common_adapter_kwargs(cfg, hf_task, allow_layers=False))

    if isinstance(cfg, PromptTuningConfigSpec):
        kwargs = {
            "task_type": hf_task,
            "num_virtual_tokens": cfg.num_virtual_tokens,
            "prompt_tuning_init": getattr(peft.PromptTuningInit, cfg.prompt_tuning_init),
        }
        if cfg.prompt_tuning_init == "TEXT":
            tok_ref = cfg.tokenizer_name_or_path or base_model
            if not tok_ref:
                raise PEFTValidationError(
                    "tokenizer_name_or_path or base_model is required when prompt_tuning_init='TEXT'."
                )
            kwargs["prompt_tuning_init_text"] = cfg.prompt_tuning_init_text
            kwargs["tokenizer_name_or_path"] = tok_ref
        if cfg.token_dim is not None:
            kwargs["token_dim"] = cfg.token_dim
        return peft.PromptTuningConfig(**kwargs)

    if isinstance(cfg, PrefixTuningConfigSpec):
        kwargs = {
            "task_type": hf_task,
            "num_virtual_tokens": cfg.num_virtual_tokens,
            "prefix_projection": cfg.prefix_projection,
        }
        for attr in ("encoder_hidden_size", "token_dim", "num_transformer_submodules", "num_attention_heads", "num_layers"):
            val = getattr(cfg, attr, None)
            if val is not None:
                kwargs[attr] = val
        return peft.PrefixTuningConfig(**kwargs)

    if isinstance(cfg, PTuningConfigSpec):
        return peft.PromptEncoderConfig(
            task_type=hf_task,
            num_virtual_tokens=cfg.num_virtual_tokens,
            encoder_reparameterization_type=cfg.encoder_reparameterization_type,
            encoder_hidden_size=cfg.encoder_hidden_size,
            encoder_num_layers=cfg.encoder_num_layers,
            encoder_dropout=cfg.encoder_dropout,
        )

    if isinstance(cfg, PolyConfigSpec):
        return peft.PolyConfig(
            **_common_adapter_kwargs(cfg, hf_task, allow_layers=False),
            r=cfg.r,
            poly_type=cfg.poly_type,
            n_tasks=cfg.n_tasks,
            n_skills=cfg.n_skills,
            n_splits=cfg.n_splits,
            init_weights=cfg.init_weights,
        )

    if isinstance(cfg, XLoRAConfigSpec):
        return peft.XLoraConfig(
            task_type=hf_task,
            hidden_size=cfg.hidden_size,
            adapters=dict(cfg.adapters),
            enable_softmax=cfg.enable_softmax,
            enable_softmax_topk=cfg.enable_softmax_topk,
            softmax_temperature=cfg.softmax_temperature,
            layerwise_scalings=cfg.layerwise_scalings,
            xlora_depth=cfg.xlora_depth,
            xlora_size=cfg.xlora_size,
            xlora_dropout_p=cfg.xlora_dropout_p,
            use_trainable_adapters=cfg.use_trainable_adapters,
        )

    raise PEFTValidationError(f"Unsupported PEFT configuration type: {type(cfg).__name__}")
