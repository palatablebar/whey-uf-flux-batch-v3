"""Midrange-anchored shift-invariant feature standardization for UF membranes."""

from .contracts import (
    NORM_SCALE_UNIT,
    ChannelMomentState,
    HousingScaleProfile,
    ScaledFluxSample,
)
from .service import (
    FluxDecayNormalizer,
    merge_channel_states,
    merge_scale_profiles,
    quantize_reading,
)

__all__ = [
    "NORM_SCALE_UNIT",
    "ChannelMomentState",
    "FluxDecayNormalizer",
    "HousingScaleProfile",
    "ScaledFluxSample",
    "merge_channel_states",
    "merge_scale_profiles",
    "quantize_reading",
]
