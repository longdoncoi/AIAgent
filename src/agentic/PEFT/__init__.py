"""Standalone Parameter-Efficient Fine-Tuning (PEFT) production microservice."""

from src.agentic.PEFT.app import create_app
from src.agentic.PEFT.catalog import (
    METHOD_CATALOG,
    get_method_metadata,
    list_methods,
    recommend_method,
)
from src.agentic.PEFT.config import PEFTServiceSettings, load_settings
from src.agentic.PEFT.estimator import estimate_resources
from src.agentic.PEFT.factory import build_bnb_config, build_peft_config, probe_ml_runtime
from src.agentic.PEFT.schemas import PEFTMethod

__version__ = "1.0.0"

__all__ = [
    "METHOD_CATALOG",
    "PEFTMethod",
    "PEFTServiceSettings",
    "__version__",
    "build_bnb_config",
    "build_peft_config",
    "create_app",
    "estimate_resources",
    "get_method_metadata",
    "list_methods",
    "load_settings",
    "probe_ml_runtime",
    "recommend_method",
]
