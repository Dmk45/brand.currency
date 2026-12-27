"""Neural forecasting models for Brand Currency.

Currently contains a Temporal Fusion Transformer (TFT) implementation with
a modified mixture-of-experts (MoE) mechanism. See
docs/design/architecture-tft-moe.md for the design rationale.
"""

from .moe import (
    AttentionExpertBank,
    LearnedParamRouter,
    MagnitudeParamRouter,
    MoEDense,
    build_param_router,
)
from .tft import TFTModel, QuantileTFT

__all__ = [
    "AttentionExpertBank",
    "LearnedParamRouter",
    "MagnitudeParamRouter",
    "MoEDense",
    "build_param_router",
    "TFTModel",
    "QuantileTFT",
]
