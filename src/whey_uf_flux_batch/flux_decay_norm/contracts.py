"""Data contracts for midrange-anchored shift-invariant feature normalization."""

from __future__ import annotations

from dataclasses import dataclass

from whey_uf_flux_batch.permeate_lot_slice.contracts import FEATURE_KEYS

NORM_SCALE_UNIT: int = 10**12


@dataclass(frozen=True, slots=True)
class ChannelMomentState:
    """Exact fixed-point sufficient statistics anchored at channel midrange."""

    channel: str
    count: int
    min_units: int
    max_units: int
    anchor_units: int
    sum_delta_units: int
    sum_sq_delta_units: int

    def to_dict(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "count": self.count,
            "min_units": self.min_units,
            "max_units": self.max_units,
            "anchor_units": self.anchor_units,
            "sum_delta_units": self.sum_delta_units,
            "sum_sq_delta_units": self.sum_sq_delta_units,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> ChannelMomentState:
        return cls(
            channel=str(raw["channel"]),
            count=int(raw["count"]),  # type: ignore[arg-type]
            min_units=int(raw["min_units"]),  # type: ignore[arg-type]
            max_units=int(raw["max_units"]),  # type: ignore[arg-type]
            anchor_units=int(raw["anchor_units"]),  # type: ignore[arg-type]
            sum_delta_units=int(raw["sum_delta_units"]),  # type: ignore[arg-type]
            sum_sq_delta_units=int(raw["sum_sq_delta_units"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class HousingScaleProfile:
    """Immutable membrane-revision scaling profile across all process channels."""

    membrane_revision: int
    channels: tuple[ChannelMomentState, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    zero_variance_channels: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "membrane_revision": self.membrane_revision,
            "channels": [ch.to_dict() for ch in self.channels],
            "means": list(self.means),
            "stds": list(self.stds),
            "zero_variance_channels": list(self.zero_variance_channels),
        }

    @classmethod
    def empty(cls, membrane_revision: int = 0) -> HousingScaleProfile:
        empty_channels = tuple(
            ChannelMomentState(
                channel=name,
                count=0,
                min_units=0,
                max_units=0,
                anchor_units=0,
                sum_delta_units=0,
                sum_sq_delta_units=0,
            )
            for name in FEATURE_KEYS
        )
        zeros = tuple(0.0 for _ in FEATURE_KEYS)
        ones = tuple(1.0 for _ in FEATURE_KEYS)
        return cls(
            membrane_revision=membrane_revision,
            channels=empty_channels,
            means=zeros,
            stds=ones,
            zero_variance_channels=FEATURE_KEYS,
        )


@dataclass(frozen=True, slots=True)
class ScaledFluxSample:
    """Normalized UF telemetry sample bound to a specific membrane revision."""

    skid_bank: str
    housing_id: str
    tick_id: int
    cip_cycle_ts: int
    membrane_revision: int
    scaled_features: tuple[float, float, float, float]
    flux_decay_lmh: float
    housing_weight: float
    raw_tmp_bar: float
    raw_solids_pct: float
