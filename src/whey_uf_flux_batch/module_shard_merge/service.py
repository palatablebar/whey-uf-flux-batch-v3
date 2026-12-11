"""Associative fixed-point integer shard summation and late-housing retraction service."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import math
from typing import Iterable

from whey_uf_flux_batch.flux_decay_norm.contracts import ScaledFluxSample

from .contracts import MICRO_FLUX_SCALE, HousingPartialSum, MergedFluxSummary, RetractionDelta

_SCALE_DEC = Decimal(MICRO_FLUX_SCALE)


def to_micro_flux(value: float) -> int:
    """Quantize a finite float into `10^12` micro-flux integer units."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value cannot enter micro-flux reducer: {value}")
    return int((Decimal(str(value)) * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def _add4(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])


def _sub4(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3])


def merge_housing_partials(left: HousingPartialSum, right: HousingPartialSum) -> HousingPartialSum:
    """Associatively sum two HousingPartialSum records for the same housing."""
    if left.housing_id != right.housing_id:
        raise ValueError(f"Housing mismatch: {left.housing_id} != {right.housing_id}")
    return HousingPartialSum(
        housing_id=left.housing_id,
        sample_count=left.sample_count + right.sample_count,
        weight_units=left.weight_units + right.weight_units,
        weighted_target_units=left.weighted_target_units + right.weighted_target_units,
        feature_sum_units=_add4(left.feature_sum_units, right.feature_sum_units),
        grad_weight_units=_add4(left.grad_weight_units, right.grad_weight_units),
        grad_bias_units=left.grad_bias_units + right.grad_bias_units,
        squared_error_units=left.squared_error_units + right.squared_error_units,
        severity_sum_units=left.severity_sum_units + right.severity_sum_units,
    )


def compute_reduction_digest(
    membrane_revision: int,
    sample_count: int,
    weight_units: int,
    weighted_target_units: int,
    feature_sum_units: tuple[int, int, int, int],
    grad_weight_units: tuple[int, int, int, int],
    grad_bias_units: int,
    squared_error_units: int,
    housing_partials: tuple[HousingPartialSum, ...],
) -> str:
    """Compute canonical SHA-256 digest over exact integer accumulators."""
    ordered = sorted(housing_partials, key=lambda h: h.housing_id)
    payload = {
        "rev": membrane_revision, "n": sample_count, "w": weight_units,
        "y": weighted_target_units, "f": list(feature_sum_units),
        "gw": list(grad_weight_units), "gb": grad_bias_units, "se": squared_error_units,
        "h": [
            [
                hp.housing_id, hp.sample_count, hp.weight_units, hp.weighted_target_units,
                list(hp.feature_sum_units), list(hp.grad_weight_units),
                hp.grad_bias_units, hp.squared_error_units, hp.severity_sum_units,
            ]
            for hp in ordered
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _build_summary_from_partials(
    membrane_revision: int,
    housing_map: dict[str, HousingPartialSum],
) -> MergedFluxSummary:
    ordered = tuple(housing_map[k] for k in sorted(housing_map) if housing_map[k].sample_count > 0)
    n_cnt = w_u = y_u = gb_u = se_u = 0
    f_u = gw_u = (0, 0, 0, 0)
    for hp in ordered:
        n_cnt += hp.sample_count
        w_u += hp.weight_units
        y_u += hp.weighted_target_units
        f_u = _add4(f_u, hp.feature_sum_units)
        gw_u = _add4(gw_u, hp.grad_weight_units)
        gb_u += hp.grad_bias_units
        se_u += hp.squared_error_units
    digest = compute_reduction_digest(membrane_revision, n_cnt, w_u, y_u, f_u, gw_u, gb_u, se_u, ordered)
    return MergedFluxSummary(membrane_revision, n_cnt, w_u, y_u, f_u, gw_u, gb_u, se_u, ordered, digest)


def merge_summaries(summaries: Iterable[MergedFluxSummary], membrane_revision: int) -> MergedFluxSummary:
    """Associatively merge any sequence of partial summaries in any order."""
    housing_map: dict[str, HousingPartialSum] = {}
    for summary in summaries:
        if summary.membrane_revision != membrane_revision:
            raise ValueError(f"Summary revision mismatch: {summary.membrane_revision} != {membrane_revision}")
        for hp in summary.housing_partials:
            prev = housing_map.get(hp.housing_id)
            housing_map[hp.housing_id] = hp if prev is None else merge_housing_partials(prev, hp)
    return _build_summary_from_partials(membrane_revision, housing_map)


def apply_housing_retraction(
    summary: MergedFluxSummary,
    retracted_partial: HousingPartialSum,
) -> tuple[MergedFluxSummary, RetractionDelta]:
    """Subtract a withdrawn housing's exact integer partial sum from `summary`."""
    housing_map = {hp.housing_id: hp for hp in summary.housing_partials}
    target = housing_map.get(retracted_partial.housing_id)
    if target is None:
        raise KeyError(f"Housing '{retracted_partial.housing_id}' not present in merged summary")
    if retracted_partial.sample_count > target.sample_count:
        raise ValueError("Retraction sample_count exceeds committed housing samples")
    rem = HousingPartialSum(
        target.housing_id,
        target.sample_count - retracted_partial.sample_count,
        target.weight_units - retracted_partial.weight_units,
        target.weighted_target_units - retracted_partial.weighted_target_units,
        _sub4(target.feature_sum_units, retracted_partial.feature_sum_units),
        _sub4(target.grad_weight_units, retracted_partial.grad_weight_units),
        target.grad_bias_units - retracted_partial.grad_bias_units,
        target.squared_error_units - retracted_partial.squared_error_units,
        target.severity_sum_units - retracted_partial.severity_sum_units,
    )
    if rem.sample_count == 0:
        del housing_map[target.housing_id]
    else:
        housing_map[target.housing_id] = rem
    updated = _build_summary_from_partials(summary.membrane_revision, housing_map)
    delta = RetractionDelta(
        retracted_partial.housing_id, retracted_partial.sample_count,
        retracted_partial.weight_units, retracted_partial.grad_weight_units,
        retracted_partial.grad_bias_units, summary.reduction_digest, updated.reduction_digest,
    )
    return (updated, delta)


class ModuleShardMerger:
    """Reduces scaled UF samples into exact fixed-point integer housing summaries."""

    def reduce_samples(
        self,
        samples: Iterable[ScaledFluxSample],
        weights: tuple[float, float, float, float],
        bias: float,
        membrane_revision: int,
    ) -> MergedFluxSummary:
        """Compute exact fixed-point gradient and severity partials per housing."""
        housing_map: dict[str, HousingPartialSum] = {}
        for sample in samples:
            if sample.membrane_revision != membrane_revision:
                raise ValueError(f"Sample revision mismatch: {sample.membrane_revision} != {membrane_revision}")
            x0, x1, x2, x3 = sample.scaled_features
            pred = weights[0] * x0 + weights[1] * x1 + weights[2] * x2 + weights[3] * x3 + bias
            res = pred - sample.flux_decay_lmh
            w = sample.housing_weight
            sev = abs(res) + 0.35 * max(sample.flux_decay_lmh, 0.0) + 0.1 * max(sample.raw_solids_pct, 0.0)
            single = HousingPartialSum(
                sample.housing_id, 1, to_micro_flux(w), to_micro_flux(w * sample.flux_decay_lmh),
                (to_micro_flux(w * x0), to_micro_flux(w * x1), to_micro_flux(w * x2), to_micro_flux(w * x3)),
                (to_micro_flux(w * res * x0), to_micro_flux(w * res * x1), to_micro_flux(w * res * x2), to_micro_flux(w * res * x3)),
                to_micro_flux(w * res), to_micro_flux(w * res * res), to_micro_flux(w * sev),
            )
            prev = housing_map.get(sample.housing_id)
            housing_map[sample.housing_id] = single if prev is None else merge_housing_partials(prev, single)
        return _build_summary_from_partials(membrane_revision, housing_map)
