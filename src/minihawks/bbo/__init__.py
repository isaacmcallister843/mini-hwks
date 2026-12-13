"""Phase 1: the 6-state Hawkes model on Databento BBO-1s data.

``compute_day_features`` + ``add_targets`` replace the original
``hawkes_system`` + ``get_feature_frames``; ``preprocess_bbo1s`` +
``fit_fixed_theta`` replace ``BBO_1_preproccess`` + hawkeslib's fit.
``minihawks.bbo.legacy`` keeps the original code to reproduce the write-up.
"""
from .engine import (DEFAULT_A, DEFAULT_MU, BBOFeatureConfig, add_targets,
                     compute_day_features, default_bbo_model)
from .preprocess import fit_fixed_theta, params_to_entry, preprocess_bbo1s

__all__ = ["compute_day_features", "add_targets", "BBOFeatureConfig", "default_bbo_model",
           "DEFAULT_MU", "DEFAULT_A", "preprocess_bbo1s", "fit_fixed_theta", "params_to_entry"]
