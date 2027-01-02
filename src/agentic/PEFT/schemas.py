"""Complete Pydantic v2 schemas for all popular PEFT methods and lifecycle operations."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PEFTMethod(StrEnum):
    """Canonical identifiers for all supported Parameter-Efficient Fine-Tuning methods."""

    LORA = "lora"
    QLORA = "qlora"
    DORA = "dora"
    RSLORA = "rslora"
    PISSA = "pissa"
    LOFTQ = "loftq"
    EVA = "eva"
    CORDA = "corda"
    ADALORA = "adalora"
    LOHA = "loha"
    LOKR = "lokr"
    VERA = "vera"
    RANDLORA = "randlora"
    VBLORA = "vblora"
    MISS = "miss"
    FOURIERFT = "fourierft"
    ROAD = "road"
    OFT = "oft"
    BOFT = "boft"
    IA3 = "ia3"
    LNTUNING = "lntuning"
    PROMPT_TUNING = "prompt_tuning"
    PREFIX_TUNING = "prefix_tuning"
    P_TUNING = "p_tuning"
    POLY = "poly"
    XLORA = "xlora"


class PEFTCategory(StrEnum):
    LOW_RANK = "low_rank"
    DECOMPOSITION_INIT = "decomposition_init"
    ORTHOGONAL = "orthogonal"
    MULTIPLICATIVE = "multiplicative"
    SOFT_PROMPT = "soft_prompt"
    ROUTING = "routing"


class TaskKind(StrEnum):
    CAUSAL_LM = "CAUSAL_LM"
    SEQ_2_SEQ_LM = "SEQ_2_SEQ_LM"
    SEQ_CLS = "SEQ_CLS"
    TOKEN_CLS = "TOKEN_CLS"
    QUESTION_ANS = "QUESTION_ANS"
    FEATURE_EXTRACTION = "FEATURE_EXTRACTION"


class TrainingObjective(StrEnum):
    SFT = "sft"
    DPO = "dpo"
    ORPO = "orpo"
    KTO = "kto"
    GRPO = "grpo"
    CLASSIFICATION = "classification"
    SEQ2SEQ = "seq2seq"


class DatasetFormat(StrEnum):
    AUTO = "auto"
    CHAT = "chat"
    ALPACA = "alpaca"
    COMPLETION = "completion"
    PREFERENCE = "preference"
    KTO = "kto"
    GRPO = "grpo"
    SEQ2SEQ = "seq2seq"


class JobStatus(StrEnum):
    QUEUED = "queued"
    PREPARING = "preparing"
    RUNNING = "running"
    EVALUATING = "evaluating"
    SAVING = "saving"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class AdapterStage(StrEnum):
    DRAFT = "draft"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class MergeCombinationType(StrEnum):
    LINEAR = "linear"
    TIES = "ties"
    DARE_LINEAR = "dare_linear"
    DARE_TIES = "dare_ties"
    CAT = "cat"
    MAGNITUDE_PRUNE = "magnitude_prune"


class PrecisionDtype(StrEnum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"


class QuantizationConfig(BaseModel):
    """BitsAndBytes quantization config used by QLoRA and optional quantized adapters."""

    model_config = ConfigDict(extra="forbid")

    bits: Literal[4, 8] = 4
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    compute_dtype: PrecisionDtype = PrecisionDtype.BF16
    quant_storage_dtype: PrecisionDtype = PrecisionDtype.BF16
    llm_int8_threshold: float = Field(default=6.0, gt=0.0)


class BaseMethodConfig(BaseModel):
    """Shared base configuration fields across PEFT strategies."""

    model_config = ConfigDict(extra="forbid")

    target_modules: list[str] | Literal["all-linear"] | None = None
    exclude_modules: list[str] | None = None
    modules_to_save: list[str] | None = None
    layers_to_transform: list[int] | None = None
    layers_pattern: str | None = None
    inference_mode: bool = False


class LoRAConfigSpec(BaseMethodConfig):
    """Standard LoRA (and flexible flags for custom init/rsLoRA/DoRA)."""

    method: Literal[PEFTMethod.LORA] = PEFTMethod.LORA
    r: int = Field(default=16, ge=1, le=2048)
    lora_alpha: int = Field(default=32, ge=1, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    fan_in_fan_out: bool = False
    use_rslora: bool = False
    use_dora: bool = False
    use_qalora: bool = False
    qalora_group_size: int = Field(default=16, ge=1)
    alpha_pattern: dict[str, int] = Field(default_factory=dict)
    rank_pattern: dict[str, int] = Field(default_factory=dict)
    init_lora_weights: bool | Literal["gaussian", "olora", "pissa", "eva", "corda", "loftq"] = True
    quantization: QuantizationConfig | None = None


class QLoRAConfigSpec(BaseMethodConfig):
    """Quantized LoRA (4-bit NF4/FP4 or 8-bit LLM.int8 + LoRA adapters)."""

    method: Literal[PEFTMethod.QLORA] = PEFTMethod.QLORA
    r: int = Field(default=16, ge=1, le=2048)
    lora_alpha: int = Field(default=32, ge=1, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    fan_in_fan_out: bool = False
    use_rslora: bool = False
    use_dora: bool = False
    target_modules: list[str] | Literal["all-linear"] | None = "all-linear"
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)


class DoRAConfigSpec(BaseMethodConfig):
    """Weight-Decomposed Low-Rank Adaptation (magnitude + directional update)."""

    method: Literal[PEFTMethod.DORA] = PEFTMethod.DORA
    r: int = Field(default=16, ge=1, le=2048)
    lora_alpha: int = Field(default=32, ge=1, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    use_rslora: bool = False
    quantization: QuantizationConfig | None = None


class RSLoRAConfigSpec(BaseMethodConfig):
    """Rank-Stabilized LoRA scaling by alpha / sqrt(r) for higher-rank stability."""

    method: Literal[PEFTMethod.RSLORA] = PEFTMethod.RSLORA
    r: int = Field(default=64, ge=1, le=2048)
    lora_alpha: int = Field(default=64, ge=1, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    use_dora: bool = False
    quantization: QuantizationConfig | None = None


class PiSSAConfigSpec(BaseMethodConfig):
    """Principal Singular values and Singular vectors Adaptation (SVD initialization)."""

    method: Literal[PEFTMethod.PISSA] = PEFTMethod.PISSA
    r: int = Field(default=16, ge=1, le=2048)
    lora_alpha: int = Field(default=16, ge=1, le=4096)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    fast_svd_niter: int = Field(default=4, ge=0, le=32)
    use_rslora: bool = False


class LoftQConfigSpec(BaseMethodConfig):
    """LoRA Fine-Tuning-Aware Quantization initialization."""

    method: Literal[PEFTMethod.LOFTQ] = PEFTMethod.LOFTQ
    r: int = Field(default=16, ge=1, le=2048)
    lora_alpha: int = Field(default=32, ge=1, le=4096)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    loftq_bits: Literal[2, 4, 8] = 4
    loftq_iter: int = Field(default=1, ge=1, le=10)
    quantization: QuantizationConfig | None = None

    @model_validator(mode="after")
    def _validate_unquantized_base(self) -> LoftQConfigSpec:
        if self.quantization is not None:
            raise ValueError(
                "LoftQ quantizes the base model internally; leave quantization=None."
            )
        return self


class EVAConfigSpec(BaseMethodConfig):
    """Explained Variance Adaptation (data-driven activation SVD init)."""

    method: Literal[PEFTMethod.EVA] = PEFTMethod.EVA
    r: int = Field(default=16, ge=1, le=2048)
    lora_alpha: int = Field(default=32, ge=1, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    rho: float = Field(default=2.0, ge=1.0, le=8.0)
    tau: float = Field(default=0.99, gt=0.0, le=1.0)
    use_label_mask: bool = True
    whiten: bool = False
    adjust_scaling_factors: bool = True


class CorDAConfigSpec(BaseMethodConfig):
    """Context-Oriented Decomposition Adaptation (task-aware calibration init)."""

    method: Literal[PEFTMethod.CORDA] = PEFTMethod.CORDA
    r: int = Field(default=16, ge=1, le=2048)
    lora_alpha: int = Field(default=16, ge=1, le=4096)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    corda_method: Literal["ipm", "kpm"] = "ipm"
    calibration_samples: int = Field(default=128, ge=8, le=4096)
    use_rslora: bool = False


class AdaLoRAConfigSpec(BaseMethodConfig):
    """Adaptive LoRA dynamically pruning/allocating rank budget during training."""

    method: Literal[PEFTMethod.ADALORA] = PEFTMethod.ADALORA
    init_r: int = Field(default=12, ge=2, le=2048)
    target_r: int = Field(default=8, ge=1, le=2048)
    lora_alpha: int = Field(default=32, ge=1, le=4096)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    tinit: int = Field(default=200, ge=0)
    tfinal: int = Field(default=1000, ge=0)
    deltaT: int = Field(default=10, ge=1)
    beta1: float = Field(default=0.85, gt=0.0, lt=1.0)
    beta2: float = Field(default=0.85, gt=0.0, lt=1.0)
    orth_reg_weight: float = Field(default=0.5, ge=0.0)
    total_step: int | None = Field(default=None, ge=1)
    bias: Literal["none", "all", "lora_only"] = "none"

    @model_validator(mode="after")
    def _validate_ranks(self) -> AdaLoRAConfigSpec:
        if self.target_r > self.init_r:
            raise ValueError("target_r must be <= init_r for AdaLoRA")
        return self


class LoHaConfigSpec(BaseMethodConfig):
    """Low-Rank Hadamard Product adaptation (LyCORIS)."""

    method: Literal[PEFTMethod.LOHA] = PEFTMethod.LOHA
    r: int = Field(default=8, ge=1, le=1024)
    alpha: int = Field(default=16, ge=1, le=2048)
    rank_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    module_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    use_effective_conv2d: bool = False
    init_weights: bool = True


class LoKrConfigSpec(BaseMethodConfig):
    """Low-Rank Kronecker Product adaptation (LyCORIS)."""

    method: Literal[PEFTMethod.LOKR] = PEFTMethod.LOKR
    r: int = Field(default=8, ge=1, le=1024)
    alpha: int = Field(default=16, ge=1, le=2048)
    rank_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    module_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    decompose_both: bool = False
    decompose_factor: int = Field(default=-1, ge=-1)
    use_effective_conv2d: bool = False
    init_weights: bool = True


class VeRAConfigSpec(BaseMethodConfig):
    """Vector-based Random Matrix Adaptation with shared frozen random projections."""

    method: Literal[PEFTMethod.VERA] = PEFTMethod.VERA
    r: int = Field(default=256, ge=1, le=4096)
    vera_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    d_initial: float = Field(default=0.1, gt=0.0)
    projection_prng_key: int = 0
    save_projection: bool = True
    bias: Literal["none", "all", "vera_only"] = "none"


class RandLoRAConfigSpec(BaseMethodConfig):
    """RandLoRA: full-rank parameter-efficient adaptation over random bases."""

    method: Literal[PEFTMethod.RANDLORA] = PEFTMethod.RANDLORA
    r: int = Field(default=32, ge=1, le=2048)
    randlora_alpha: int = Field(default=64, ge=1, le=4096)
    randlora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    fan_in_fan_out: bool = False
    save_projection: bool = True
    bias: Literal["none", "all", "randlora_only"] = "none"


class VBLoRAConfigSpec(BaseMethodConfig):
    """Vector-Bank Low-Rank Adaptation sharing a compact trainable vector bank."""

    method: Literal[PEFTMethod.VBLORA] = PEFTMethod.VBLORA
    r: int = Field(default=4, ge=1, le=256)
    num_vectors: int = Field(default=512, ge=16, le=65_536)
    vector_length: int = Field(default=256, ge=16, le=8192)
    topk: int = Field(default=2, ge=1, le=16)
    vblora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "vblora_only"] = "none"


class MiSSConfigSpec(BaseMethodConfig):
    """Matrix Shard Sharing (MiSS; successor to removed BoneConfig in peft>=0.19)."""

    method: Literal[PEFTMethod.MISS] = PEFTMethod.MISS
    r: int = Field(default=64, ge=2, le=2048)
    init_weights: bool | Literal["bat", "mini"] = True
    mini_r: int | None = Field(default=None, ge=1, le=2048)
    bias: Literal["none", "all", "MiSS_only"] = "none"

    @model_validator(mode="after")
    def _validate_mini(self) -> MiSSConfigSpec:
        if self.init_weights == "mini" and self.mini_r is None:
            raise ValueError("mini_r is required when MiSS init_weights='mini'")
        return self


class FourierFTConfigSpec(BaseMethodConfig):
    """Frequency-domain adaptation learning sparse 2D Fourier coefficients."""

    method: Literal[PEFTMethod.FOURIERFT] = PEFTMethod.FOURIERFT
    n_frequency: int = Field(default=1000, ge=1, le=1_000_000)
    scaling: float = Field(default=150.0, gt=0.0)
    random_loc_seed: int = 777
    bias: Literal["none", "all", "fourier_only"] = "none"


class RoAdConfigSpec(BaseMethodConfig):
    """2D Rotary Adaptation (RoAd)."""

    method: Literal[PEFTMethod.ROAD] = PEFTMethod.ROAD
    variant: Literal["road_1", "road_2", "road_4"] = "road_1"
    group_size: int = Field(default=64, ge=1, le=2048)
    init_weights: bool = True


class OFTConfigSpec(BaseMethodConfig):
    """Orthogonal Fine-Tuning (preserves hyperspherical energy)."""

    method: Literal[PEFTMethod.OFT] = PEFTMethod.OFT
    r: int = Field(default=0, ge=0, le=2048)
    oft_block_size: int = Field(default=32, ge=0, le=2048)
    module_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    coft: bool = False
    eps: float = Field(default=6e-5, gt=0.0)
    block_share: bool = False
    use_cayley_neumann: bool = True
    num_cayley_neumann_terms: int = Field(default=5, ge=1, le=20)
    bias: Literal["none", "all", "oft_only"] = "none"

    @model_validator(mode="after")
    def _validate_block(self) -> OFTConfigSpec:
        if self.r == 0 and self.oft_block_size == 0:
            raise ValueError("Either r or oft_block_size must be > 0 for OFT")
        if self.r > 0 and self.oft_block_size > 0:
            raise ValueError("r and oft_block_size are mutually exclusive for OFT; set only one > 0")
        return self


class BOFTConfigSpec(BaseMethodConfig):
    """Butterfly Orthogonal Fine-Tuning."""

    method: Literal[PEFTMethod.BOFT] = PEFTMethod.BOFT
    boft_block_size: int = Field(default=4, ge=0, le=1024)
    boft_block_num: int = Field(default=0, ge=0, le=1024)
    boft_n_butterfly_factor: int = Field(default=1, ge=1, le=16)
    module_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "boft_only"] = "none"

    @model_validator(mode="after")
    def _validate_boft(self) -> BOFTConfigSpec:
        if self.boft_block_size == 0 and self.boft_block_num == 0:
            raise ValueError("Either boft_block_size or boft_block_num must be > 0 for BOFT")
        if self.boft_block_size > 0 and self.boft_block_num > 0:
            raise ValueError(
                "boft_block_size and boft_block_num are mutually exclusive for BOFT; set only one > 0"
            )
        return self


class IA3ConfigSpec(BaseMethodConfig):
    """Infused Adapter by Inhibiting and Amplifying Inner Activations."""

    method: Literal[PEFTMethod.IA3] = PEFTMethod.IA3
    feedforward_modules: list[str] | None = None
    fan_in_fan_out: bool = False
    init_ia3_weights: bool = True


class LnTuningConfigSpec(BaseMethodConfig):
    """LayerNorm / RMSNorm selective tuning."""

    method: Literal[PEFTMethod.LNTUNING] = PEFTMethod.LNTUNING


class PromptTuningConfigSpec(BaseModel):
    """Continuous soft prompts prepended to input embeddings."""

    model_config = ConfigDict(extra="forbid")

    method: Literal[PEFTMethod.PROMPT_TUNING] = PEFTMethod.PROMPT_TUNING
    num_virtual_tokens: int = Field(default=20, ge=1, le=1024)
    prompt_tuning_init: Literal["RANDOM", "TEXT"] = "TEXT"
    prompt_tuning_init_text: str = "Classify or answer the following request accurately:"
    tokenizer_name_or_path: str | None = None
    token_dim: int | None = Field(default=None, ge=1)


class PrefixTuningConfigSpec(BaseModel):
    """Trainable virtual key-value prefix tensors injected into every attention layer."""

    model_config = ConfigDict(extra="forbid")

    method: Literal[PEFTMethod.PREFIX_TUNING] = PEFTMethod.PREFIX_TUNING
    num_virtual_tokens: int = Field(default=20, ge=1, le=1024)
    encoder_hidden_size: int | None = Field(default=None, ge=1)
    prefix_projection: bool = True
    token_dim: int | None = Field(default=None, ge=1)
    num_transformer_submodules: int | None = Field(default=None, ge=1)
    num_attention_heads: int | None = Field(default=None, ge=1)
    num_layers: int | None = Field(default=None, ge=1)


class PTuningConfigSpec(BaseModel):
    """P-Tuning v1/v2 using an LSTM or MLP prompt encoder."""

    model_config = ConfigDict(extra="forbid")

    method: Literal[PEFTMethod.P_TUNING] = PEFTMethod.P_TUNING
    num_virtual_tokens: int = Field(default=20, ge=1, le=1024)
    encoder_reparameterization_type: Literal["MLP", "LSTM"] = "MLP"
    encoder_hidden_size: int = Field(default=128, ge=16, le=4096)
    encoder_num_layers: int = Field(default=2, ge=1, le=8)
    encoder_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)


class PolyConfigSpec(BaseMethodConfig):
    """Polytropon multi-task modular skill routing over low-rank adapters."""

    method: Literal[PEFTMethod.POLY] = PEFTMethod.POLY
    r: int = Field(default=8, ge=1, le=512)
    poly_type: Literal["poly"] = "poly"
    n_tasks: int = Field(default=4, ge=1, le=256)
    n_skills: int = Field(default=4, ge=1, le=256)
    n_splits: int = Field(default=1, ge=1, le=64)
    init_weights: bool = True


class XLoRAConfigSpec(BaseModel):
    """Mixture-of-LoRA dynamic per-layer scaling over pre-trained adapters."""

    model_config = ConfigDict(extra="forbid")

    method: Literal[PEFTMethod.XLORA] = PEFTMethod.XLORA
    hidden_size: int = Field(default=4096, ge=64, le=32_768)
    adapters: dict[str, str] = Field(min_length=1)
    adapter_revisions: dict[str, str] = Field(default_factory=dict)
    enable_softmax: bool = True
    enable_softmax_topk: bool = False
    softmax_temperature: float = Field(default=1.0, gt=0.0)
    layerwise_scalings: bool = False
    xlora_depth: int = Field(default=1, ge=1, le=8)
    xlora_size: int = Field(default=2048, ge=64, le=16_384)
    xlora_dropout_p: float = Field(default=0.2, ge=0.0, lt=1.0)
    use_trainable_adapters: bool = False


PEFTMethodConfig = Annotated[
    LoRAConfigSpec
    | QLoRAConfigSpec
    | DoRAConfigSpec
    | RSLoRAConfigSpec
    | PiSSAConfigSpec
    | LoftQConfigSpec
    | EVAConfigSpec
    | CorDAConfigSpec
    | AdaLoRAConfigSpec
    | LoHaConfigSpec
    | LoKrConfigSpec
    | VeRAConfigSpec
    | RandLoRAConfigSpec
    | VBLoRAConfigSpec
    | MiSSConfigSpec
    | FourierFTConfigSpec
    | RoAdConfigSpec
    | OFTConfigSpec
    | BOFTConfigSpec
    | IA3ConfigSpec
    | LnTuningConfigSpec
    | PromptTuningConfigSpec
    | PrefixTuningConfigSpec
    | PTuningConfigSpec
    | PolyConfigSpec
    | XLoRAConfigSpec,
    Field(discriminator="method"),
]


class DatasetSpec(BaseModel):
    """Source and formatting specification for training/evaluation datasets."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["local", "huggingface", "inline"] = "local"
    path_or_id: str = Field(min_length=1, max_length=512)
    split: str = "train"
    eval_split: str | None = None
    eval_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    revision: str | None = None
    format: DatasetFormat = DatasetFormat.AUTO
    text_field: str = "text"
    prompt_field: str = "prompt"
    chosen_field: str = "chosen"
    rejected_field: str = "rejected"
    max_samples: int | None = Field(default=None, ge=1, le=10_000_000)
    deduplicate: bool = True
    inline_records: list[dict[str, object]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_inline(self) -> DatasetSpec:
        if self.source_type == "inline" and not self.inline_records:
            raise ValueError("inline_records must be non-empty when source_type='inline'")
        return self


class OptimizerHyperparams(BaseModel):
    """Training hyperparameters aligned with Transformers / TRL Trainers."""

    model_config = ConfigDict(extra="forbid")

    num_train_epochs: float = Field(default=1.0, gt=0.0, le=100.0)
    max_steps: int = Field(default=-1, ge=-1, le=1_000_000)
    per_device_train_batch_size: int = Field(default=2, ge=1, le=1024)
    per_device_eval_batch_size: int = Field(default=2, ge=1, le=1024)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=1024)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    warmup_steps: int | None = Field(default=None, ge=0, le=100_000)
    lr_scheduler_type: Literal[
        "linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"
    ] = "cosine"
    optimizer: Literal[
        "adamw_torch_fused",
        "adamw_torch",
        "paged_adamw_8bit",
        "paged_adamw_32bit",
        "adamw_bnb_8bit",
        "adafactor",
        "sgd",
    ] = "adamw_torch_fused"
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=100.0)
    max_seq_length: int = Field(default=2048, ge=64, le=262_144)
    packing: bool = False
    gradient_checkpointing: bool = True
    precision: PrecisionDtype = PrecisionDtype.BF16
    logging_steps: int = Field(default=10, ge=1, le=10_000)
    eval_steps: int = Field(default=100, ge=1, le=100_000)
    save_steps: int = Field(default=200, ge=1, le=100_000)
    save_total_limit: int = Field(default=3, ge=1, le=50)
    seed: int = Field(default=42, ge=0)
    # Alignment-specific knobs (DPO/ORPO/KTO/GRPO)
    dpo_beta: float = Field(default=0.1, gt=0.0, le=10.0)
    dpo_loss_type: Literal["sigmoid", "hinge", "ipo", "kto_pair"] = "sigmoid"
    orpo_beta: float = Field(default=0.1, gt=0.0, le=10.0)
    kto_beta: float = Field(default=0.1, gt=0.0, le=10.0)
    grpo_num_generations: int = Field(default=4, ge=2, le=64)
    neftune_noise_alpha: float | None = Field(default=None, ge=0.0, le=50.0)


class CreateTrainingJobRequest(BaseModel):
    """Request payload for submitting a PEFT fine-tuning job."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    base_model: str = Field(min_length=1, max_length=256)
    base_model_revision: str | None = None
    task_type: TaskKind = TaskKind.CAUSAL_LM
    objective: TrainingObjective = TrainingObjective.SFT
    peft_config: PEFTMethodConfig
    dataset: DatasetSpec
    hyperparams: OptimizerHyperparams = Field(default_factory=OptimizerHyperparams)
    resume_from_checkpoint: str | None = None
    merge_on_complete: bool = False
    num_labels: int | None = Field(default=None, ge=2, le=10_000)
    model_params_billions: float | None = Field(default=None, gt=0.01, le=2000.0)
    description: str = Field(default="", max_length=1000)
    tags: list[str] = Field(default_factory=list, max_length=20)
    dry_run: bool = False
    simulated: bool = False


class EstimateRequest(BaseModel):
    """Resource estimation & recommendation request (runs without GPU)."""

    model_config = ConfigDict(extra="forbid")

    model_params_billions: float = Field(gt=0.01, le=2000.0)
    hidden_size: int = Field(default=4096, ge=64, le=32_768)
    num_layers: int = Field(default=32, ge=1, le=512)
    num_attention_heads: int = Field(default=32, ge=1, le=512)
    vocab_size: int = Field(default=128_256, ge=1000, le=512_000)
    peft_config: PEFTMethodConfig
    hyperparams: OptimizerHyperparams = Field(default_factory=OptimizerHyperparams)
    gpu_vram_gb: float = Field(default=24.0, gt=0.0, le=2048.0)


class EstimateResponse(BaseModel):
    method: PEFTMethod
    total_params: int
    trainable_params: int
    trainable_ratio_percent: float
    base_weights_vram_gb: float
    adapter_vram_gb: float
    optimizer_vram_gb: float
    gradients_vram_gb: float
    activations_vram_gb: float
    overhead_vram_gb: float
    estimated_total_vram_gb: float
    adapter_disk_mb: float
    fits_target_gpu: bool
    warnings: list[str]
    recommendations: list[str]


class RecommendMethodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_params_billions: float = Field(gt=0.01, le=2000.0)
    gpu_vram_gb: float = Field(gt=1.0, le=2048.0)
    priority: Literal["memory", "quality", "speed", "minimal_storage", "multitask"] = "quality"
    task_type: TaskKind = TaskKind.CAUSAL_LM
    merge_required: bool = True


class RecommendMethodResponse(BaseModel):
    recommended_method: PEFTMethod
    rationale: str
    alternatives: list[PEFTMethod]
    suggested_config: dict[str, object]


class TrainingMetrics(BaseModel):
    step: int = 0
    epoch: float = 0.0
    train_loss: float | None = None
    eval_loss: float | None = None
    learning_rate: float | None = None
    grad_norm: float | None = None
    tokens_per_second: float | None = None
    peak_vram_gb: float | None = None


class JobRecord(BaseModel):
    """Persisted training job record with lineage and live progress metrics."""

    job_id: str
    tenant_id: str
    created_by: str
    name: str
    base_model: str
    base_model_revision: str | None = None
    task_type: TaskKind
    objective: TrainingObjective
    method: PEFTMethod
    peft_config: dict[str, object]
    dataset: dict[str, object]
    hyperparams: dict[str, object]
    status: JobStatus
    progress_percent: float = 0.0
    current_step: int = 0
    total_steps: int | None = None
    adapter_id: str | None = None
    checkpoint_dir: str | None = None
    merged_export_dir: str | None = None
    latest_metrics: TrainingMetrics | None = None
    estimate: EstimateResponse | None = None
    error_message: str | None = None
    simulated: bool = False
    idempotency_key: str | None = None
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobEvent(BaseModel):
    seq: int
    job_id: str
    event_type: str
    message: str
    metrics: dict[str, object] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AdapterRecord(BaseModel):
    """Immutable registered adapter artifact metadata with SHA-256 integrity."""

    adapter_id: str
    tenant_id: str
    job_id: str | None = None
    name: str
    version: str = "1.0.0"
    base_model: str
    base_model_revision: str | None = None
    method: PEFTMethod
    task_type: TaskKind
    stage: AdapterStage = AdapterStage.DRAFT
    artifact_path: str
    merged_export_path: str | None = None
    sha256_manifest: dict[str, str] = Field(default_factory=dict)
    bundle_sha256: str = ""
    size_bytes: int = 0
    trainable_params: int = 0
    eval_metrics: dict[str, float] = Field(default_factory=dict)
    peft_config: dict[str, object] = Field(default_factory=dict)
    dataset_digest: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PromoteAdapterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: AdapterStage
    reason: str = Field(default="", max_length=500)


class MergeAdaptersRequest(BaseModel):
    """Merge multiple compatible adapters into a single registered adapter artifact."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    adapter_ids: list[str] = Field(min_length=2, max_length=16)
    weights: list[float] | None = None
    combination_type: MergeCombinationType = MergeCombinationType.TIES
    density: float = Field(default=0.5, gt=0.0, le=1.0)
    majority_sign_method: Literal["total", "frequency"] = "total"
    precision: PrecisionDtype = PrecisionDtype.BF16
    merge_into_base: bool = False
    simulated: bool = False

    @model_validator(mode="after")
    def _validate_weights(self) -> MergeAdaptersRequest:
        if self.weights is not None:
            if len(self.weights) != len(self.adapter_ids):
                raise ValueError("weights length must match adapter_ids length")
            if any(not math.isfinite(w) for w in self.weights):
                raise ValueError("weights must contain only finite numbers (no NaN/Inf)")
            if all(w == 0.0 for w in self.weights):
                raise ValueError("weights must not all be zero")
        return self


class ExportMergedModelRequest(BaseModel):
    """Merge a single adapter into its base model and export safetensors weights."""

    model_config = ConfigDict(extra="forbid")

    output_name: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    max_shard_size: str = Field(default="5GB", pattern=r"^[1-9][0-9]*(MB|GB)$")
    precision: PrecisionDtype = PrecisionDtype.BF16
    safe_serialization: Literal[True] = True
    simulated: bool = False


class MethodMetadata(BaseModel):
    """Catalog metadata describing one PEFT strategy."""

    method: PEFTMethod
    display_name: str
    category: PEFTCategory
    peft_config_class: str
    paper: str
    summary: str
    supports_merge_and_unload: bool
    supports_quantized_base: bool
    supports_adapter_merging: bool
    relative_memory: Literal["ultra_low", "low", "medium", "high"]
    relative_quality: Literal["medium", "high", "very_high"]
    recommended_lr: str
    recommended_for: list[str]
    caveats: list[str]
    default_config: dict[str, object]
