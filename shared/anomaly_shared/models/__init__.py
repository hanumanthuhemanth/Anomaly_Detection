"""ML model architectures shared between detector and trainer."""

from anomaly_shared.models.hybrid_model import (
    DROPOUT_DEFAULT,
    FF_DIM_DEFAULT,
    HIDDEN_DIM_DEFAULT,
    INPUT_DIM_DEFAULT,
    LSTM_LAYERS_DEFAULT,
    N_HEADS_DEFAULT,
    HybridAnomalyModel,
)

__all__ = [
    "DROPOUT_DEFAULT",
    "FF_DIM_DEFAULT",
    "HIDDEN_DIM_DEFAULT",
    "INPUT_DIM_DEFAULT",
    "LSTM_LAYERS_DEFAULT",
    "N_HEADS_DEFAULT",
    "HybridAnomalyModel",
]
