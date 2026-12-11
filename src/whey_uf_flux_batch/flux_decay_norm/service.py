"""Midrange-anchored shift-invariant feature standardization service."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import math
from typing import Iterable

from whey_uf_flux_batch.permeate_lot_slice.contracts import FEATURE_KEYS, PermeateFrame

from .contracts import NORM_SCALE_UNIT, ChannelMomentState, HousingScaleProfile, ScaledFluxSample

_UNIT_DEC = Decimal(NORM_SCALE_UNIT)
_UNIT_SQ_DEC = Decimal(NORM_SCALE_UNIT * NORM_SCALE_UNIT)


def quantize_reading(value: float) -> int:
    """Convert a finite float into fixed-point `10^12` micro-units deterministically."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite telemetry value cannot be quantized: {value}")
    return int((Decimal(str(value)) * _UNIT_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def _shift_moment_state(state: ChannelMomentState, new_anchor: int) -> tuple[int, int]:
    """Shift exact integer first and second moments from `state.anchor_units` to `new_anchor`."""
    if state.count == 0:
        return (0, 0)
    shift = state.anchor_units - new_anchor
    s1 = state.sum_delta_units + state.count * shift
    s2 = state.sum_sq_delta_units + 2 * shift * state.sum_delta_units + state.count * shift * shift
    return (s1, s2)


def merge_channel_states(left: ChannelMomentState, right: ChannelMomentState) -> ChannelMomentState:
    """Associatively merge two midrange-anchored channel states in exact integer math."""
    if left.channel != right.channel:
        raise ValueError(f"Channel mismatch: {left.channel} != {right.channel}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    new_min, new_max = min(left.min_units, right.min_units), max(left.max_units, right.max_units)
    new_anchor = (new_min + new_max) // 2
    ls1, ls2 = _shift_moment_state(left, new_anchor)
    rs1, rs2 = _shift_moment_state(right, new_anchor)
    return ChannelMomentState(
        left.channel, left.count + right.count, new_min, new_max, new_anchor, ls1 + rs1, ls2 + rs2
    )


def _finalize_channel_stats(state: ChannelMomentState, min_variance_floor: float) -> tuple[float, float, bool]:
    """Compute exact shift-invariant `(mean, std, is_zero_var)` from integer moments."""
    if state.count == 0:
        return (0.0, 1.0, True)
    mean_dec = (Decimal(state.anchor_units) + Decimal(state.sum_delta_units) / Decimal(state.count)) / _UNIT_DEC
    mean_val = float(mean_dec)
    var_num = state.count * state.sum_sq_delta_units - state.sum_delta_units * state.sum_delta_units
    if var_num <= 0:
        return (mean_val, 1.0, True)
    var_val = float(Decimal(var_num) / (Decimal(state.count * state.count) * _UNIT_SQ_DEC))
    if var_val <= min_variance_floor:
        return (mean_val, 1.0, True)
    return (mean_val, math.sqrt(var_val), False)


def _profile_from_states(
    states: tuple[ChannelMomentState, ...],
    membrane_revision: int,
    min_variance_floor: float,
) -> HousingScaleProfile:
    means, stds, zero_vars = [], [], []
    for st in states:
        m_val, s_val, is_zv = _finalize_channel_stats(st, min_variance_floor)
        means.append(m_val)
        stds.append(s_val)
        if is_zv:
            zero_vars.append(st.channel)
    return HousingScaleProfile(membrane_revision, states, tuple(means), tuple(stds), tuple(zero_vars))


def merge_scale_profiles(
    left: HousingScaleProfile,
    right: HousingScaleProfile,
    membrane_revision: int,
    min_variance_floor: float = 1e-12,
) -> HousingScaleProfile:
    """Merge two HousingScaleProfiles with exact midrange-recentered integer moments."""
    merged = tuple(
        merge_channel_states(cl, cr) for cl, cr in zip(left.channels, right.channels, strict=True)
    )
    return _profile_from_states(merged, membrane_revision, min_variance_floor)


class FluxDecayNormalizer:
    """Stateful midrange-anchored normalizer with revision fencing and safe rollback."""

    def __init__(self, min_variance_floor: float = 1e-12) -> None:
        if min_variance_floor < 0.0 or not math.isfinite(min_variance_floor):
            raise ValueError("min_variance_floor must be finite and non-negative")
        self._min_variance_floor = min_variance_floor
        self._active_profile = HousingScaleProfile.empty(membrane_revision=0)

    @property
    def active_profile(self) -> HousingScaleProfile:
        return self._active_profile

    def fit_profile(self, frames: Iterable[PermeateFrame], membrane_revision: int) -> HousingScaleProfile:
        """Fit a shift-invariant profile from valid frames using midrange anchoring."""
        valid = [f for f in frames if not f.is_flush_pad]
        if not valid:
            return HousingScaleProfile.empty(membrane_revision=membrane_revision)
        states: list[ChannelMomentState] = []
        for idx, channel in enumerate(FEATURE_KEYS):
            q_vals = [quantize_reading(f.feature_vector()[idx]) for f in valid]
            lo, hi = min(q_vals), max(q_vals)
            anchor = (lo + hi) // 2
            s1 = sum(qv - anchor for qv in q_vals)
            s2 = sum((qv - anchor) * (qv - anchor) for qv in q_vals)
            states.append(ChannelMomentState(channel, len(q_vals), lo, hi, anchor, s1, s2))
        return _profile_from_states(tuple(states), membrane_revision, self._min_variance_floor)

    def update_profile(self, frames: Iterable[PermeateFrame], membrane_revision: int) -> HousingScaleProfile:
        """Merge a batch profile into the active scaling profile under `membrane_revision`."""
        batch_prof = self.fit_profile(frames, membrane_revision)
        self._active_profile = merge_scale_profiles(
            self._active_profile, batch_prof, membrane_revision, self._min_variance_floor
        )
        return self._active_profile

    def transform_frames(
        self,
        frames: Iterable[PermeateFrame],
        profile: HousingScaleProfile | None = None,
    ) -> tuple[ScaledFluxSample, ...]:
        """Standardize frames point-wise using exact shifted differences against `profile`."""
        active = profile if profile is not None else self._active_profile
        zv_set = set(active.zero_variance_channels)
        out: list[ScaledFluxSample] = []
        for frame in frames:
            if frame.is_flush_pad:
                continue
            raw_vec = frame.feature_vector()
            norm_vals: list[float] = []
            for idx, channel in enumerate(FEATURE_KEYS):
                st = active.channels[idx]
                if st.count == 0 or channel in zv_set:
                    norm_vals.append(0.0)
                    continue
                q_val = quantize_reading(raw_vec[idx])
                num = Decimal((q_val - st.anchor_units) * st.count - st.sum_delta_units)
                norm_vals.append(float(num / (Decimal(st.count) * _UNIT_DEC)) / active.stds[idx])
            out.append(
                ScaledFluxSample(
                    frame.skid_bank, frame.housing_id, frame.tick_id, frame.cip_cycle_ts,
                    active.membrane_revision,
                    (norm_vals[0], norm_vals[1], norm_vals[2], norm_vals[3]),
                    frame.flux_decay_lmh, frame.housing_weight, frame.tmp_bar, frame.protein_solids_pct,
                )
            )
        return tuple(out)

    def restore_profile(self, profile: HousingScaleProfile) -> None:
        """Atomically restore scaling profile during revision rollback."""
        self._active_profile = profile

    def profile_from_dict(self, raw: dict[str, object]) -> HousingScaleProfile:
        """Deserialize a persisted HousingScaleProfile."""
        states = tuple(
            ChannelMomentState.from_dict(item)  # type: ignore[arg-type]
            for item in raw["channels"]  # type: ignore[union-attr]
        )
        return _profile_from_states(states, int(raw["membrane_revision"]), self._min_variance_floor)  # type: ignore[arg-type]
