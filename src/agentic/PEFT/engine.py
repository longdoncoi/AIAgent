"""Production PEFT training, alignment, multi-adapter merge, and export engine.

Aligned with `transformers>=5.25.0`, `peft>=0.22.0`, `trl>=1.21.0`, and `bitsandbytes>=0.51.0`:
- Uses Transformers v5 `dtype=` and `warmup_steps=` (float ratio or int steps).
- Imports `ORPOConfig` / `ORPOTrainer` from `trl.experimental.orpo`.
- Runs real CorDA (`preprocess_corda` + `get_peft_model`) and tokenized EVA calibration.
- Flattens `selected_adapters` output so merged adapters load straight from `artifact_path`.
- Enforces `safetensors` serialization and supports all task architectures.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agentic.PEFT.catalog import get_method_metadata
from src.agentic.PEFT.config import PEFTServiceSettings
from src.agentic.PEFT.dataset import build_hf_datasets
from src.agentic.PEFT.errors import (
    PEFTCapabilityError,
    PEFTJobCancelledError,
    PEFTValidationError,
)
from src.agentic.PEFT.factory import (
    build_bnb_config,
    build_peft_config,
    require_packages,
    resolve_torch_dtype,
)
from src.agentic.PEFT.registry import compute_directory_manifest
from src.agentic.PEFT.schemas import (
    AdaLoRAConfigSpec,
    CreateTrainingJobRequest,
    DatasetSpec,
    MergeCombinationType,
    PEFTMethod,
    PrecisionDtype,
    QLoRAConfigSpec,
    QuantizationConfig,
    TaskKind,
    TrainingMetrics,
    TrainingObjective,
    XLoRAConfigSpec,
)
from src.agentic.PEFT.security import safe_resolve_under

ProgressCallback = Callable[[str, str, float, TrainingMetrics | None], None]


@dataclass(frozen=True)
class EngineResult:
    adapter_dir: Path
    checkpoint_dir: Path
    merged_export_dir: Path | None
    trainable_params: int
    total_steps: int
    final_metrics: TrainingMetrics
    eval_metrics: dict[str, float]
    dataset_digest: str | None
    sha256_manifest: dict[str, str]
    bundle_sha256: str
    size_bytes: int


def _count_trainable_params(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _resolve_model_cls(task_type: TaskKind) -> Any:
    require_packages("transformers")
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForQuestionAnswering,
        AutoModelForSeq2SeqLM,
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
    )

    model_cls_map: dict[TaskKind, Any] = {
        TaskKind.CAUSAL_LM: AutoModelForCausalLM,
        TaskKind.SEQ_2_SEQ_LM: AutoModelForSeq2SeqLM,
        TaskKind.SEQ_CLS: AutoModelForSequenceClassification,
        TaskKind.TOKEN_CLS: AutoModelForTokenClassification,
        TaskKind.QUESTION_ANS: AutoModelForQuestionAnswering,
        TaskKind.FEATURE_EXTRACTION: AutoModelForCausalLM,
    }
    return model_cls_map[task_type]


def _model_input_device(model: Any) -> Any:
    if hasattr(model, "device"):
        dev = model.device
        if str(dev) != "meta":
            return dev
    for param in model.parameters():
        if str(param.device) != "meta":
            return param.device
    return "cpu"


def _extract_calibration_texts(train_ds: Any, spec: DatasetSpec, limit: int) -> list[str]:
    texts: list[str] = []
    count = min(limit, len(train_ds))
    for i in range(count):
        row = train_ds[i]
        if spec.text_field in row and isinstance(row[spec.text_field], str):
            texts.append(row[spec.text_field])
        elif "text" in row and isinstance(row["text"], str):
            texts.append(row["text"])
        elif spec.prompt_field in row and isinstance(row[spec.prompt_field], str):
            prompt = row[spec.prompt_field]
            chosen = row.get(spec.chosen_field, "")
            texts.append(f"{prompt}\n{chosen}".strip())
        elif "prompt" in row and isinstance(row["prompt"], str):
            texts.append(row["prompt"])
        elif "messages" in row and isinstance(row["messages"], list):
            parts = [str(m.get("content", "")) for m in row["messages"] if isinstance(m, dict)]
            texts.append("\n".join(parts))
        elif "input" in row and isinstance(row["input"], str):
            texts.append(row["input"])
        elif "instruction" in row and isinstance(row["instruction"], str):
            texts.append(row["instruction"])
        elif "source" in row and isinstance(row["source"], str):
            texts.append(row["source"])
    if not texts:
        raise PEFTValidationError(
            "Unable to extract text samples from dataset for CorDA/EVA calibration."
        )
    return texts


def _prepare_classification_or_seq2seq_dataset(
    ds: Any,
    *,
    objective: TrainingObjective,
    tokenizer: Any,
    max_seq_length: int,
    spec: DatasetSpec,
) -> Any:
    cols = set(ds.column_names)
    if "input_ids" in cols:
        return ds

    if objective == TrainingObjective.CLASSIFICATION:
        def _tokenize_cls(batch: dict[str, list[Any]]) -> dict[str, Any]:
            raw_texts = batch.get(spec.text_field) or batch.get("text") or batch.get("prompt") or []
            enc = tokenizer(
                [str(t) for t in raw_texts],
                truncation=True,
                padding="max_length",
                max_length=min(max_seq_length, 1024),
            )
            labels = batch.get("labels") if "labels" in batch else batch.get("label")
            if labels is not None:
                enc["labels"] = labels
            return dict(enc)

        return ds.map(_tokenize_cls, batched=True)

    if objective == TrainingObjective.SEQ2SEQ:
        pair_candidates = (
            ("source", "target"),
            ("instruction", "output"),
            ("input", "output"),
            ("prompt", "completion"),
            ("input", "summary"),
        )
        matched_pair = next((pair for pair in pair_candidates if set(pair).issubset(cols)), None)
        if matched_pair is None:
            raise PEFTValidationError(
                "SEQ2SEQ dataset must contain paired source and target columns.",
                columns=sorted(cols),
            )
        src_col, tgt_col = matched_pair

        def _tokenize_s2s(batch: dict[str, list[Any]]) -> dict[str, Any]:
            enc = tokenizer(
                [str(s) for s in batch[src_col]],
                truncation=True,
                max_length=max_seq_length,
            )
            target_enc = tokenizer(
                text_target=[str(t) for t in batch[tgt_col]],
                truncation=True,
                max_length=max_seq_length,
            )
            enc["labels"] = target_enc["input_ids"]
            return dict(enc)

        return ds.map(_tokenize_s2s, batched=True)

    return ds


def _resolve_load_dtype(precision: PrecisionDtype) -> Any:
    """Resolve torch load dtype compatible with the host device (CPU fallback to fp32)."""
    require_packages("torch")
    import torch

    if not torch.cuda.is_available():
        if precision in {PrecisionDtype.BF16, PrecisionDtype.FP16}:
            return torch.float32
        return resolve_torch_dtype(precision)
    if precision == PrecisionDtype.BF16 and not torch.cuda.is_bf16_supported():
        raise PEFTValidationError(
            "Target CUDA device does not support bf16; select precision='fp16' or 'fp32'."
        )
    return resolve_torch_dtype(precision)


def _load_base_model(
    req: CreateTrainingJobRequest,
    settings: PEFTServiceSettings,
) -> tuple[Any, Any]:
    require_packages("torch", "transformers")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        req.base_model,
        revision=req.base_model_revision,
        trust_remote_code=settings.training.allow_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_cls = _resolve_model_cls(req.task_type)

    quant: QuantizationConfig | None = getattr(req.peft_config, "quantization", None)
    if isinstance(req.peft_config, QLoRAConfigSpec):
        quant = req.peft_config.quantization

    load_kwargs: dict[str, Any] = {
        "revision": req.base_model_revision,
        "trust_remote_code": settings.training.allow_remote_code,
        "device_map": settings.training.default_device_map,
        "use_safetensors": settings.storage.enforce_safetensors,
    }
    if req.num_labels is not None and req.task_type in {TaskKind.SEQ_CLS, TaskKind.TOKEN_CLS}:
        load_kwargs["num_labels"] = req.num_labels
    if quant is not None:
        load_kwargs["quantization_config"] = build_bnb_config(quant)
    else:
        # Transformers v5.x standardized on `dtype=` instead of `torch_dtype=`.
        load_kwargs["dtype"] = _resolve_load_dtype(req.hyperparams.precision)

    model = model_cls.from_pretrained(req.base_model, **load_kwargs)
    if quant is not None:
        require_packages("peft")
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=req.hyperparams.gradient_checkpointing
        )
    elif req.hyperparams.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model, tokenizer


def _resolve_precision_and_optim(req: CreateTrainingJobRequest) -> tuple[bool, bool, str]:
    require_packages("torch")
    import torch

    hp = req.hyperparams
    # Reuses _resolve_load_dtype so non-bf16 GPU rejection lives in one place.
    resolved_dtype = _resolve_load_dtype(hp.precision)
    use_bf16 = resolved_dtype == torch.bfloat16
    use_fp16 = resolved_dtype == torch.float16
    optim = hp.optimizer
    if not torch.cuda.is_available() and optim == "adamw_torch_fused":
        optim = "adamw_torch"
    return use_bf16, use_fp16, optim


def _resolve_merge_export_dir(
    settings: PEFTServiceSettings,
    *,
    job_name: str,
    job_id: str,
    tenant_id: str | None,
) -> Path:
    export_root = (
        safe_resolve_under(settings.exports_dir, tenant_id)
        if tenant_id
        else settings.exports_dir
    )
    return export_root / f"{job_name}-{job_id[:8]}"


def _build_trainer(
    *,
    req: CreateTrainingJobRequest,
    model: Any,
    tokenizer: Any,
    train_ds: Any,
    eval_ds: Any | None,
    checkpoint_dir: Path,
    callback: Any,
) -> Any:
    hp = req.hyperparams
    use_bf16, use_fp16, optim = _resolve_precision_and_optim(req)
    # Transformers v5.0 removed `warmup_ratio` and merged ratio floats into `warmup_steps`.
    warmup_steps_value: int | float = (
        hp.warmup_steps if hp.warmup_steps is not None else hp.warmup_ratio
    )
    common_args: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": hp.num_train_epochs,
        "max_steps": hp.max_steps,
        "per_device_train_batch_size": hp.per_device_train_batch_size,
        "per_device_eval_batch_size": hp.per_device_eval_batch_size,
        "gradient_accumulation_steps": hp.gradient_accumulation_steps,
        "learning_rate": hp.learning_rate,
        "weight_decay": hp.weight_decay,
        "warmup_steps": warmup_steps_value,
        "lr_scheduler_type": hp.lr_scheduler_type,
        "optim": optim,
        "max_grad_norm": hp.max_grad_norm,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": hp.gradient_checkpointing,
        "logging_steps": hp.logging_steps,
        "eval_strategy": "steps" if eval_ds is not None else "no",
        "eval_steps": hp.eval_steps,
        "save_steps": hp.save_steps,
        "save_total_limit": hp.save_total_limit,
        "save_safetensors": True,
        "seed": hp.seed,
        "report_to": "none",
    }
    if hp.neftune_noise_alpha is not None:
        common_args["neftune_noise_alpha"] = hp.neftune_noise_alpha

    if req.objective == TrainingObjective.SFT:
        require_packages("trl")
        from trl import SFTConfig, SFTTrainer

        args = SFTConfig(
            **common_args,
            max_length=hp.max_seq_length,
            packing=hp.packing,
            dataset_text_field="text",
        )
        return SFTTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            callbacks=[callback],
        )

    if req.objective == TrainingObjective.DPO:
        require_packages("trl")
        from trl import DPOConfig, DPOTrainer

        args = DPOConfig(
            **common_args,
            beta=hp.dpo_beta,
            loss_type=hp.dpo_loss_type,
            max_length=hp.max_seq_length,
        )
        return DPOTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            callbacks=[callback],
        )

    if req.objective == TrainingObjective.ORPO:
        require_packages("trl")
        try:
            # TRL >= 1.0 relocated ORPO into trl.experimental.orpo.
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer
        except ImportError as exc:
            raise PEFTCapabilityError(
                "Installed `trl` package does not expose `trl.experimental.orpo` (ORPOConfig/ORPOTrainer)."
            ) from exc

        args = ORPOConfig(
            **common_args,
            beta=hp.orpo_beta,
            max_length=hp.max_seq_length,
        )
        return ORPOTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            callbacks=[callback],
        )

    if req.objective == TrainingObjective.KTO:
        require_packages("trl")
        from trl import KTOConfig, KTOTrainer

        args = KTOConfig(
            **common_args,
            beta=hp.kto_beta,
            max_length=hp.max_seq_length,
        )
        return KTOTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            callbacks=[callback],
        )

    if req.objective == TrainingObjective.GRPO:
        require_packages("trl")
        from trl import GRPOConfig, GRPOTrainer

        def exact_match_reward(
            completions: list[Any], answer: list[str] | None = None, **_: Any
        ) -> list[float]:
            if not answer:
                return [0.0 for _ in completions]
            rewards: list[float] = []
            for comp, gold in zip(completions, answer, strict=False):
                text = comp if isinstance(comp, str) else str(comp)
                rewards.append(1.0 if gold.strip() and gold.strip() in text else 0.0)
            return rewards

        args = GRPOConfig(
            **common_args,
            num_generations=hp.grpo_num_generations,
            max_completion_length=min(512, hp.max_seq_length),
        )
        return GRPOTrainer(
            model=model,
            reward_funcs=exact_match_reward,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            callbacks=[callback],
        )

    require_packages("transformers")
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, Trainer, TrainingArguments

    if req.objective == TrainingObjective.SEQ2SEQ:
        s2s_args = Seq2SeqTrainingArguments(**common_args)
        return Seq2SeqTrainer(
            model=model,
            args=s2s_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            callbacks=[callback],
        )
    cls_args = TrainingArguments(**common_args)
    return Trainer(
        model=model,
        args=cls_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        callbacks=[callback],
    )


def execute_training_job(
    *,
    job_id: str,
    req: CreateTrainingJobRequest,
    settings: PEFTServiceSettings,
    cancel_event: Any,
    on_progress: ProgressCallback,
    resolved_resume_checkpoint: str | None = None,
    resolved_xlora_adapters: dict[str, str] | None = None,
    tenant_id: str | None = None,
) -> EngineResult:
    """Run real HuggingFace PEFT/TRL training synchronously (run inside subprocess or worker thread)."""
    require_packages("torch", "transformers", "peft", "datasets", "safetensors")
    import torch
    from peft import get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import TrainerCallback

    adapter_dir = settings.adapters_dir / job_id
    checkpoint_dir = settings.checkpoints_dir / job_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    on_progress("preparing", f"Loading base model '{req.base_model}' and dataset...", 5.0, None)
    model, tokenizer = _load_base_model(req, settings)
    if cancel_event.is_set():
        raise PEFTJobCancelledError(f"Job '{job_id}' cancelled during model load.")

    train_ds, eval_ds, ds_summary = build_hf_datasets(
        req.dataset, req.objective, settings, tokenizer=tokenizer
    )
    if req.objective in {TrainingObjective.CLASSIFICATION, TrainingObjective.SEQ2SEQ}:
        train_ds = _prepare_classification_or_seq2seq_dataset(
            train_ds,
            objective=req.objective,
            tokenizer=tokenizer,
            max_seq_length=req.hyperparams.max_seq_length,
            spec=req.dataset,
        )
        if eval_ds is not None:
            eval_ds = _prepare_classification_or_seq2seq_dataset(
                eval_ds,
                objective=req.objective,
                tokenizer=tokenizer,
                max_seq_length=req.hyperparams.max_seq_length,
                spec=req.dataset,
            )

    estimated_steps = (
        req.hyperparams.max_steps
        if req.hyperparams.max_steps > 0
        else max(
            1,
            math.ceil(
                (len(train_ds) * req.hyperparams.num_train_epochs)
                / max(
                    1,
                    req.hyperparams.per_device_train_batch_size
                    * req.hyperparams.gradient_accumulation_steps,
                )
            ),
        )
    )

    peft_spec = req.peft_config
    if isinstance(peft_spec, XLoRAConfigSpec) and resolved_xlora_adapters is not None:
        peft_spec = peft_spec.model_copy(update={"adapters": dict(resolved_xlora_adapters)})

    peft_cfg = build_peft_config(
        peft_spec,
        task_type=req.task_type,
        base_model=req.base_model,
        total_steps=estimated_steps if isinstance(peft_spec, AdaLoRAConfigSpec) else None,
    )

    # Specialized SVD/activation-calibration initializers (CorDA / EVA).
    if peft_spec.method == PEFTMethod.CORDA:
        from peft.tuners.lora.corda import preprocess_corda

        on_progress("preparing", "Running CorDA calibration preprocessing...", 12.0, None)
        calib_texts = _extract_calibration_texts(train_ds, req.dataset, peft_spec.calibration_samples)
        input_device = _model_input_device(model)

        def _run_calib() -> None:
            model.eval()
            with torch.no_grad():
                for text in calib_texts:
                    inputs = tokenizer(
                        text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=req.hyperparams.max_seq_length,
                    )
                    inputs = {k: v.to(input_device) for k, v in inputs.items()}
                    model(**inputs)

        # Must run BEFORE get_peft_model(); then wrap with get_peft_model().
        preprocess_corda(model, peft_cfg, run_model=_run_calib)
        peft_model = get_peft_model(model, peft_cfg)
    elif peft_spec.method == PEFTMethod.EVA:
        from peft.tuners.lora.eva import initialize_lora_eva_weights

        on_progress("preparing", "Collecting tokenized EVA activation statistics...", 12.0, None)
        calib_texts = _extract_calibration_texts(train_ds, req.dataset, 64)
        tokenized = tokenizer(
            calib_texts,
            padding=True,
            truncation=True,
            max_length=req.hyperparams.max_seq_length,
            return_tensors="pt",
        )

        class _TensorMapDataset(Dataset):  # type: ignore[misc]
            def __init__(self, enc: dict[str, Any]) -> None:
                self._enc = enc

            def __len__(self) -> int:
                return int(self._enc["input_ids"].shape[0])

            def __getitem__(self, idx: int) -> dict[str, Any]:
                return {k: v[idx] for k, v in self._enc.items()}

        eva_loader: DataLoader[Any] = DataLoader(_TensorMapDataset(dict(tokenized)), batch_size=2)
        peft_model = get_peft_model(model, peft_cfg, low_cpu_mem_usage=True)
        initialize_lora_eva_weights(peft_model, dataloader=eva_loader)
    else:
        peft_model = get_peft_model(model, peft_cfg)

    trainable_params = _count_trainable_params(peft_model)
    latest_metrics = TrainingMetrics(step=0, epoch=0.0)

    class _StreamingCallback(TrainerCallback):  # type: ignore[misc]
        def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> Any:
            if cancel_event.is_set():
                control.should_training_stop = True
            return control

        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **_: Any,
        ) -> None:
            nonlocal latest_metrics
            logs = logs or {}
            total = max(1, state.max_steps or estimated_steps)
            pct = min(90.0, 15.0 + (state.global_step / total) * 75.0)
            peak_gb: float | None = None
            if torch.cuda.is_available():
                peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            latest_metrics = TrainingMetrics(
                step=int(state.global_step),
                epoch=float(state.epoch or 0.0),
                train_loss=float(logs["loss"]) if "loss" in logs else latest_metrics.train_loss,
                eval_loss=float(logs["eval_loss"]) if "eval_loss" in logs else latest_metrics.eval_loss,
                learning_rate=float(logs["learning_rate"]) if "learning_rate" in logs else latest_metrics.learning_rate,
                grad_norm=float(logs["grad_norm"]) if "grad_norm" in logs else latest_metrics.grad_norm,
                peak_vram_gb=peak_gb,
            )
            on_progress("running", f"Step {state.global_step}/{total}", pct, latest_metrics)

    trainer = _build_trainer(
        req=req,
        model=peft_model,
        tokenizer=tokenizer,
        train_ds=train_ds,
        eval_ds=eval_ds,
        checkpoint_dir=checkpoint_dir,
        callback=_StreamingCallback(),
    )

    on_progress(
        "running",
        f"Training started with {trainable_params:,} trainable params.",
        15.0,
        latest_metrics,
    )
    trainer.train(resume_from_checkpoint=resolved_resume_checkpoint)
    if cancel_event.is_set():
        raise PEFTJobCancelledError(f"Job '{job_id}' cancelled during training.")

    eval_metrics: dict[str, float] = {}
    if eval_ds is not None:
        on_progress("evaluating", "Running final evaluation pass...", 92.0, latest_metrics)
        raw_eval = trainer.evaluate()
        eval_metrics = {k: float(v) for k, v in raw_eval.items() if isinstance(v, (int, float))}
        if "eval_loss" in eval_metrics:
            latest_metrics.eval_loss = eval_metrics["eval_loss"]

    on_progress("saving", "Saving adapter weights (safetensors)...", 95.0, latest_metrics)
    peft_model.save_pretrained(str(adapter_dir), safe_serialization=settings.storage.enforce_safetensors)
    tokenizer.save_pretrained(str(adapter_dir))
    (adapter_dir / "peft_service_metadata.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "base_model": req.base_model,
                "base_model_revision": req.base_model_revision,
                "method": peft_spec.method.value,
                "objective": req.objective.value,
                "task_type": req.task_type.value,
                "trainable_params": trainable_params,
                "dataset_digest": ds_summary.sha256_digest,
                "eval_metrics": eval_metrics,
                "peft_config": peft_spec.model_dump(mode="json"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    merged_dir: Path | None = None
    if req.merge_on_complete:
        meta = get_method_metadata(peft_spec.method)
        if not meta.supports_merge_and_unload:
            raise PEFTValidationError(
                f"Method '{peft_spec.method.value}' does not support merge_and_unload."
            )
        on_progress("saving", "Merging adapter into base model...", 98.0, latest_metrics)
        merged_dir = _resolve_merge_export_dir(
            settings, job_name=req.name, job_id=job_id, tenant_id=tenant_id
        )
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model = peft_model.merge_and_unload()
        merged_model.save_pretrained(
            str(merged_dir), safe_serialization=settings.storage.enforce_safetensors
        )
        tokenizer.save_pretrained(str(merged_dir))

    manifest, bundle_sha, total_size = compute_directory_manifest(adapter_dir)
    return EngineResult(
        adapter_dir=adapter_dir,
        checkpoint_dir=checkpoint_dir,
        merged_export_dir=merged_dir,
        trainable_params=trainable_params,
        total_steps=max(latest_metrics.step, 1),
        final_metrics=latest_metrics,
        eval_metrics=eval_metrics,
        dataset_digest=ds_summary.sha256_digest,
        sha256_manifest=manifest,
        bundle_sha256=bundle_sha,
        size_bytes=total_size,
    )


def execute_simulated_job(
    *,
    job_id: str,
    req: CreateTrainingJobRequest,
    settings: PEFTServiceSettings,
    trainable_params: int,
    dataset_digest: str | None,
    cancel_event: threading.Event,
    on_progress: ProgressCallback,
    tenant_id: str | None = None,
) -> EngineResult:
    """Dev/CI dry-run execution path writing real metadata manifests without a GPU."""
    adapter_dir = settings.adapters_dir / job_id
    checkpoint_dir = settings.checkpoints_dir / job_id
    if settings.storage.backend != "memory":
        adapter_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    total_steps = req.hyperparams.max_steps if req.hyperparams.max_steps > 0 else 5
    total_steps = min(total_steps, 10)
    on_progress("preparing", "[SIMULATED] Preparing virtual base model and dataset.", 10.0, None)
    latest = TrainingMetrics(step=0, epoch=0.0, train_loss=2.4)
    for step in range(1, total_steps + 1):
        if cancel_event.is_set():
            raise PEFTJobCancelledError(f"Simulated job '{job_id}' cancelled.")
        time.sleep(0.05)
        loss = round(2.4 * math.exp(-0.28 * step) + 0.35, 4)
        latest = TrainingMetrics(
            step=step,
            epoch=round(step / total_steps * req.hyperparams.num_train_epochs, 3),
            train_loss=loss,
            eval_loss=round(loss + 0.04, 4),
            learning_rate=req.hyperparams.learning_rate,
            grad_norm=round(0.9 / (step**0.5), 4),
            tokens_per_second=1250.0,
            peak_vram_gb=0.0,
        )
        pct = 15.0 + (step / total_steps) * 75.0
        on_progress("running", f"[SIMULATED] Step {step}/{total_steps} loss={loss}", pct, latest)

    eval_metrics = {"eval_loss": float(latest.eval_loss or 0.0)}
    merged_dir: Path | None = None
    if settings.storage.backend != "memory":
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": req.peft_config.method.value.upper(),
                    "base_model_name_or_path": req.base_model,
                    "simulated": True,
                    **req.peft_config.model_dump(mode="json"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (adapter_dir / "peft_service_metadata.json").write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "simulated": True,
                    "dataset_digest": dataset_digest,
                    "trainable_params": trainable_params,
                    "eval_metrics": eval_metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if req.merge_on_complete:
            merged_dir = _resolve_merge_export_dir(
                settings, job_name=req.name, job_id=job_id, tenant_id=tenant_id
            )
            merged_dir.mkdir(parents=True, exist_ok=True)
            (merged_dir / "export_manifest.json").write_text(
                json.dumps({"simulated": True, "adapter_job_id": job_id}, indent=2),
                encoding="utf-8",
            )

    manifest, bundle_sha, total_size = compute_directory_manifest(adapter_dir)
    return EngineResult(
        adapter_dir=adapter_dir,
        checkpoint_dir=checkpoint_dir,
        merged_export_dir=merged_dir,
        trainable_params=trainable_params,
        total_steps=total_steps,
        final_metrics=latest,
        eval_metrics=eval_metrics,
        dataset_digest=dataset_digest,
        sha256_manifest=manifest,
        bundle_sha256=bundle_sha,
        size_bytes=total_size,
    )


def _flatten_saved_adapter_dir(output_dir: Path, adapter_name: str) -> None:
    """Move files saved by PEFT under `<output_dir>/<adapter_name>/` up to `<output_dir>/`."""
    nested = output_dir / adapter_name
    if not nested.is_dir():
        return
    for item in nested.iterdir():
        dest = output_dir / item.name
        if dest.exists():
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        shutil.move(str(item), str(dest))
    nested.rmdir()


def merge_adapters_on_disk(
    *,
    base_model: str,
    base_model_revision: str | None,
    task_type: TaskKind,
    precision: PrecisionDtype,
    adapter_paths: list[Path],
    adapter_names: list[str],
    weights: list[float],
    combination_type: MergeCombinationType,
    density: float,
    majority_sign_method: str,
    output_dir: Path,
    merge_into_base: bool,
    settings: PEFTServiceSettings,
) -> tuple[dict[str, str], str, int]:
    """Merge multiple compatible PEFT adapters via `add_weighted_adapter` (real HF stack)."""
    require_packages("torch", "transformers", "peft", "safetensors")
    from peft import PeftModel
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    model_cls = _resolve_model_cls(task_type)
    model = model_cls.from_pretrained(
        base_model,
        revision=base_model_revision,
        dtype=_resolve_load_dtype(precision),
        device_map=settings.training.default_device_map,
        trust_remote_code=settings.training.allow_remote_code,
        use_safetensors=settings.storage.enforce_safetensors,
    )
    peft_model = PeftModel.from_pretrained(model, str(adapter_paths[0]), adapter_name=adapter_names[0])
    for path, name in zip(adapter_paths[1:], adapter_names[1:], strict=True):
        peft_model.load_adapter(str(path), adapter_name=name)

    merged_name = "merged"
    peft_model.add_weighted_adapter(
        adapters=adapter_names,
        weights=weights,
        adapter_name=merged_name,
        combination_type=combination_type.value,
        density=density,
        majority_sign_method=majority_sign_method,
    )
    peft_model.set_adapter(merged_name)

    if merge_into_base:
        final_model = peft_model.merge_and_unload()
        final_model.save_pretrained(str(output_dir), safe_serialization=True)
        tok = AutoTokenizer.from_pretrained(
            base_model,
            revision=base_model_revision,
            trust_remote_code=settings.training.allow_remote_code,
        )
        tok.save_pretrained(str(output_dir))
    else:
        peft_model.save_pretrained(
            str(output_dir),
            selected_adapters=[merged_name],
            safe_serialization=True,
        )
        # Flatten `<output_dir>/merged/` into `<output_dir>/` so PeftModel.from_pretrained loads it directly.
        _flatten_saved_adapter_dir(output_dir, merged_name)
    return compute_directory_manifest(output_dir)


def export_merged_adapter_on_disk(
    *,
    base_model: str,
    base_model_revision: str | None,
    task_type: TaskKind,
    precision: PrecisionDtype,
    adapter_path: Path,
    output_dir: Path,
    max_shard_size: str,
    settings: PEFTServiceSettings,
) -> tuple[dict[str, str], str, int]:
    """Merge a single adapter into its base model and export sharded safetensors weights."""
    require_packages("torch", "transformers", "peft", "safetensors")
    from peft import PeftModel
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    model_cls = _resolve_model_cls(task_type)
    model = model_cls.from_pretrained(
        base_model,
        revision=base_model_revision,
        dtype=_resolve_load_dtype(precision),
        device_map=settings.training.default_device_map,
        trust_remote_code=settings.training.allow_remote_code,
        use_safetensors=settings.storage.enforce_safetensors,
    )
    peft_model = PeftModel.from_pretrained(model, str(adapter_path))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(
        str(output_dir),
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        revision=base_model_revision,
        trust_remote_code=settings.training.allow_remote_code,
    )
    tokenizer.save_pretrained(str(output_dir))
    return compute_directory_manifest(output_dir)
