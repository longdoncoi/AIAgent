"""Safe dataset validation, formatting, deduplication, and digest computation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agentic.PEFT.config import PEFTServiceSettings
from src.agentic.PEFT.errors import PEFTNotFoundError, PEFTValidationError
from src.agentic.PEFT.factory import require_packages
from src.agentic.PEFT.schemas import DatasetFormat, DatasetSpec, TrainingObjective
from src.agentic.PEFT.security import safe_resolve_under, validate_dataset_reference


@dataclass(frozen=True)
class DatasetSummary:
    source_type: str
    resolved_format: DatasetFormat
    record_count: int
    duplicates_removed: int
    sha256_digest: str
    columns: tuple[str, ...]


def _detect_format(
    sample: dict[str, Any],
    declared: DatasetFormat,
    spec: DatasetSpec,
    *,
    objective: TrainingObjective | None = None,
) -> DatasetFormat:
    if declared != DatasetFormat.AUTO:
        return declared
    keys = set(sample.keys())
    if {spec.chosen_field, spec.rejected_field}.issubset(keys):
        return DatasetFormat.PREFERENCE
    if {"messages"}.issubset(keys):
        return DatasetFormat.CHAT
    if {"prompt", "completion", "label"}.issubset(keys):
        return DatasetFormat.KTO
    if {"prompt", "answer"}.issubset(keys):
        return DatasetFormat.GRPO
    if objective == TrainingObjective.SEQ2SEQ and (
        {"source", "target"}.issubset(keys)
        or {"input", "output"}.issubset(keys)
        or {"prompt", "completion"}.issubset(keys)
        or {"instruction", "output"}.issubset(keys)
        or {"input", "summary"}.issubset(keys)
    ):
        return DatasetFormat.SEQ2SEQ
    if {"instruction", "output"}.issubset(keys):
        return DatasetFormat.ALPACA
    if {"source", "target"}.issubset(keys) or {"input", "output"}.issubset(keys) or {"prompt", "completion"}.issubset(keys):
        return DatasetFormat.SEQ2SEQ
    if spec.text_field in keys or (
        objective == TrainingObjective.CLASSIFICATION and ({"text", "prompt"} & keys)
    ):
        return DatasetFormat.COMPLETION
    raise PEFTValidationError(
        "Unable to auto-detect dataset format from record keys.",
        keys=sorted(keys),
    )


def _canonical_record_digest(record: dict[str, Any]) -> str:
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_local_records(path: Path, *, max_bytes: int) -> list[dict[str, Any]]:
    if not path.exists() or not path.is_file():
        raise PEFTNotFoundError("Dataset file not found.", path=path.name)
    size = path.stat().st_size
    if size > max_bytes:
        raise PEFTValidationError(
            f"Dataset file exceeds maximum allowed size ({max_bytes} bytes).",
            size_bytes=size,
        )
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                if not isinstance(item, dict):
                    raise PEFTValidationError(f"JSONL line {idx} must be a JSON object.")
                records.append(item)
        return records
    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, list) or not all(isinstance(r, dict) for r in parsed):
            raise PEFTValidationError("JSON dataset must be a list of JSON objects.")
        return parsed
    raise PEFTValidationError(
        f"Unsupported local dataset extension '{suffix}'. Use .jsonl or .json (or HuggingFace source for parquet/arrow)."
    )


def validate_and_summarize_dataset(
    spec: DatasetSpec,
    objective: TrainingObjective,
    settings: PEFTServiceSettings,
) -> tuple[list[dict[str, Any]] | None, DatasetSummary]:
    """Validate dataset reference, check schema alignment with objective, and hash records."""
    validate_dataset_reference(spec.source_type, spec.path_or_id, spec.revision, settings)

    if spec.source_type == "huggingface":
        digest = hashlib.sha256(
            f"hf:{spec.path_or_id}:{spec.revision or 'unpinned'}:{spec.split}".encode()
        ).hexdigest()
        resolved = spec.format if spec.format != DatasetFormat.AUTO else _default_format_for_objective(objective)
        return None, DatasetSummary(
            source_type="huggingface",
            resolved_format=resolved,
            record_count=spec.max_samples or 0,
            duplicates_removed=0,
            sha256_digest=digest,
            columns=(),
        )

    if spec.source_type == "inline":
        raw_records = list(spec.inline_records)
    else:
        path = safe_resolve_under(settings.datasets_dir, spec.path_or_id)
        raw_records = _load_local_records(path, max_bytes=settings.storage.max_dataset_file_bytes)

    if not raw_records:
        raise PEFTValidationError("Dataset contains zero records.")

    resolved_format = _detect_format(raw_records[0], spec.format, spec, objective=objective)
    columns_set = set(raw_records[0].keys())
    _assert_objective_format_compat(objective, resolved_format, columns=columns_set)

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    hasher = hashlib.sha256()
    dup_count = 0
    for rec in raw_records:
        rec_hash = _canonical_record_digest(rec)
        if spec.deduplicate:
            if rec_hash in seen:
                dup_count += 1
                continue
            seen.add(rec_hash)
        deduped.append(rec)
        hasher.update(rec_hash.encode("ascii"))
        if spec.max_samples is not None and len(deduped) >= spec.max_samples:
            break

    columns = tuple(sorted(deduped[0].keys()))
    return deduped, DatasetSummary(
        source_type=spec.source_type,
        resolved_format=resolved_format,
        record_count=len(deduped),
        duplicates_removed=dup_count,
        sha256_digest=hasher.hexdigest(),
        columns=columns,
    )


def _default_format_for_objective(objective: TrainingObjective) -> DatasetFormat:
    if objective in {TrainingObjective.DPO, TrainingObjective.ORPO}:
        return DatasetFormat.PREFERENCE
    if objective == TrainingObjective.KTO:
        return DatasetFormat.KTO
    if objective == TrainingObjective.GRPO:
        return DatasetFormat.GRPO
    if objective == TrainingObjective.SEQ2SEQ:
        return DatasetFormat.SEQ2SEQ
    return DatasetFormat.CHAT


def _assert_objective_format_compat(
    objective: TrainingObjective,
    fmt: DatasetFormat,
    *,
    columns: set[str] | None = None,
) -> None:
    if objective == TrainingObjective.SFT and fmt in {
        DatasetFormat.PREFERENCE,
        DatasetFormat.KTO,
        DatasetFormat.GRPO,
        DatasetFormat.SEQ2SEQ,
    }:
        raise PEFTValidationError(
            f"Objective 'sft' is incompatible with dataset format '{fmt.value}'.",
            dataset_format=fmt.value,
        )
    if objective in {TrainingObjective.DPO, TrainingObjective.ORPO} and fmt != DatasetFormat.PREFERENCE:
        raise PEFTValidationError(
            f"Objective '{objective.value}' requires 'preference' format (chosen/rejected).",
            dataset_format=fmt.value,
        )
    if objective == TrainingObjective.KTO and fmt != DatasetFormat.KTO:
        raise PEFTValidationError(
            "Objective 'kto' requires 'kto' dataset format (prompt/completion/label).",
            dataset_format=fmt.value,
        )
    if objective == TrainingObjective.GRPO and fmt != DatasetFormat.GRPO:
        raise PEFTValidationError(
            "Objective 'grpo' requires 'grpo' dataset format (prompt/answer).",
            dataset_format=fmt.value,
        )
    if (
        objective == TrainingObjective.CLASSIFICATION
        and columns is not None
        and not ({"label", "labels"} & columns)
    ):
        raise PEFTValidationError(
            "Objective 'classification' requires a 'label' or 'labels' column.",
            columns=sorted(columns),
        )
    if (
        objective == TrainingObjective.SEQ2SEQ
        and columns is not None
        and not (
            ({"input", "output"}.issubset(columns))
            or ({"source", "target"}.issubset(columns))
            or ({"prompt", "completion"}.issubset(columns))
            or ({"instruction", "output"}.issubset(columns))
            or ({"input", "summary"}.issubset(columns))
        )
    ):
        raise PEFTValidationError(
            "Objective 'seq2seq' requires paired source/target columns "
            "(input/output, source/target, prompt/completion, instruction/output, or input/summary).",
            columns=sorted(columns),
        )


def format_record_to_text(record: dict[str, Any], fmt: DatasetFormat, spec: DatasetSpec) -> str:
    """Normalize SFT chat/alpaca/completion records into a training text string."""
    if fmt == DatasetFormat.COMPLETION:
        return str(record.get(spec.text_field, ""))
    if fmt == DatasetFormat.ALPACA:
        instruction = str(record.get("instruction", "")).strip()
        inp = str(record.get("input", "")).strip()
        output = str(record.get("output", "")).strip()
        if inp:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
        return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
    if fmt == DatasetFormat.CHAT:
        messages = record.get("messages", [])
        if isinstance(messages, list):
            parts = [f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}" for m in messages if isinstance(m, dict)]
            return "\n".join(parts)
    return str(record.get(spec.text_field, ""))


def build_hf_datasets(
    spec: DatasetSpec,
    objective: TrainingObjective,
    settings: PEFTServiceSettings,
    tokenizer: Any | None = None,
) -> tuple[Any, Any | None, DatasetSummary]:
    """Load real HuggingFace `Dataset` train/eval splits for Trainer execution."""
    require_packages("datasets")
    from datasets import Dataset, load_dataset

    records, summary = validate_and_summarize_dataset(spec, objective, settings)
    if spec.source_type == "huggingface":
        ds_train = load_dataset(
            spec.path_or_id,
            split=spec.split,
            revision=spec.revision,
        )
        if spec.max_samples is not None:
            ds_train = ds_train.select(range(min(spec.max_samples, len(ds_train))))
        if len(ds_train) == 0:
            raise PEFTValidationError("HuggingFace dataset split is empty.")
        cols = set(ds_train.column_names)
        detected_hf = _detect_format(dict.fromkeys(cols, ""), spec.format, spec, objective=objective)
        _assert_objective_format_compat(objective, detected_hf, columns=cols)
        if objective == TrainingObjective.SFT and "text" not in cols:
            def _to_text(row: dict[str, Any]) -> dict[str, str]:
                if (
                    detected_hf == DatasetFormat.CHAT
                    and tokenizer is not None
                    and hasattr(tokenizer, "apply_chat_template")
                    and isinstance(row.get("messages"), list)
                ):
                    txt = tokenizer.apply_chat_template(
                        row["messages"], tokenize=False, add_generation_prompt=False
                    )
                else:
                    txt = format_record_to_text(row, detected_hf, spec)
                return {"text": txt}

            ds_train = ds_train.map(_to_text)
        ds_eval = (
            load_dataset(spec.path_or_id, split=spec.eval_split, revision=spec.revision)
            if spec.eval_split
            else None
        )
        if ds_eval is not None:
            if len(ds_eval) == 0:
                raise PEFTValidationError("HuggingFace eval split is empty.")
            eval_cols = set(ds_eval.column_names)
            detected_eval = _detect_format(
                dict.fromkeys(eval_cols, ""), spec.format, spec, objective=objective
            )
            _assert_objective_format_compat(objective, detected_eval, columns=eval_cols)
            if objective == TrainingObjective.SFT and "text" not in eval_cols:
                ds_eval = ds_eval.map(
                    lambda row: {
                        "text": (
                            tokenizer.apply_chat_template(
                                row["messages"], tokenize=False, add_generation_prompt=False
                            )
                            if detected_eval == DatasetFormat.CHAT
                            and tokenizer is not None
                            and hasattr(tokenizer, "apply_chat_template")
                            and isinstance(row.get("messages"), list)
                            else format_record_to_text(row, detected_eval, spec)
                        )
                    }
                )
        summary = DatasetSummary(
            source_type="huggingface",
            resolved_format=detected_hf,
            record_count=len(ds_train),
            duplicates_removed=0,
            sha256_digest=summary.sha256_digest,
            columns=tuple(sorted(cols)),
        )
    else:
        assert records is not None
        if objective == TrainingObjective.SFT and summary.resolved_format in {
            DatasetFormat.CHAT,
            DatasetFormat.ALPACA,
            DatasetFormat.COMPLETION,
        }:
            formatted: list[dict[str, Any]] = []
            for rec in records:
                if (
                    summary.resolved_format == DatasetFormat.CHAT
                    and tokenizer is not None
                    and hasattr(tokenizer, "apply_chat_template")
                    and isinstance(rec.get("messages"), list)
                ):
                    text = tokenizer.apply_chat_template(
                        rec["messages"], tokenize=False, add_generation_prompt=False
                    )
                else:
                    text = format_record_to_text(rec, summary.resolved_format, spec)
                formatted.append({"text": text})
            full_ds = Dataset.from_list(formatted)
        else:
            full_ds = Dataset.from_list(records)

        if spec.eval_ratio > 0.0 and len(full_ds) >= 2:
            split_ds = full_ds.train_test_split(test_size=spec.eval_ratio, seed=settings.training.default_seed)
            ds_train, ds_eval = split_ds["train"], split_ds["test"]
        else:
            ds_train, ds_eval = full_ds, None

    return ds_train, ds_eval, summary
