"""RevisitMem: External Spatial Memory for Continuous Building Monitoring in Satellite Time Series."""

from .calibration import fit_isotonic_curve, apply_calibration
from .geo_align import estimate_fft_shift, align_prior_to_roof_map, translate_array
from .memory import (
    Binary1BitMap,
    CumulativeLongTermMap,
    RevisitMemPipeline,
    RevisitMemoryPipeline,
    ShortTermEvidence,
    SingleChannelU16Map,
    lexicographic_rank,
    multi_lag_confirmation,
)
from .metrics import (
    RegionEvaluator,
    average_precision,
    bipartite_match_one_to_one,
    paired_bootstrap_ci,
)
from .storage import (
    StorageTierSummary,
    decode_1bit_mask,
    decode_exact_bbox_masks,
    encode_1bit_mask,
    encode_exact_bbox_masks,
    encode_fifo_frame,
    project_geographic_footprint_gb,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CumulativeLongTermMap",
    "SingleChannelU16Map",
    "Binary1BitMap",
    "ShortTermEvidence",
    "RevisitMemPipeline",
    "RevisitMemoryPipeline",
    "multi_lag_confirmation",
    "lexicographic_rank",
    "estimate_fft_shift",
    "align_prior_to_roof_map",
    "translate_array",
    "fit_isotonic_curve",
    "apply_calibration",
    "encode_exact_bbox_masks",
    "decode_exact_bbox_masks",
    "encode_1bit_mask",
    "decode_1bit_mask",
    "encode_fifo_frame",
    "project_geographic_footprint_gb",
    "StorageTierSummary",
    "RegionEvaluator",
    "bipartite_match_one_to_one",
    "average_precision",
    "paired_bootstrap_ci",
]
