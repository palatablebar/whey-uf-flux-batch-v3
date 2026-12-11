"""Polyak-averaged micro-batch gradient scheduler with clipping and rollback discard."""

from __future__ import annotations

from decimal import Decimal
import math

from whey_uf_flux_batch.module_shard_merge.contracts import MergedFluxSummary

from .contracts import (
    GradStepReceipt,
    SchedulerConfig,
    SchedulerStateSnapshot,
    StagedGradBuffer,
    StaleRevisionError,
)


def compute_cip_learning_rate(
    base_lr: float,
    cip_decay_rate: float,
    cip_stage: int,
) -> float:
    """Compute CIP-cycle decayed learning rate `base_lr / (1 + decay * stage)`."""
    if base_lr <= 0.0 or not math.isfinite(base_lr):
        raise ValueError("base_lr must be finite and positive")
    if cip_decay_rate < 0.0 or not math.isfinite(cip_decay_rate):
        raise ValueError("cip_decay_rate must be finite and non-negative")
    stage = max(0, cip_stage)
    return base_lr / (1.0 + cip_decay_rate * stage)


def clip_gradient_vector(
    grad_weights: tuple[float, float, float, float],
    grad_bias: float,
    max_norm: float,
) -> tuple[tuple[float, float, float, float], float, float, float, bool]:
    """Apply deterministic L2 norm clipping to `(grad_weights, grad_bias)`."""
    if max_norm <= 0.0 or not math.isfinite(max_norm):
        raise ValueError("max_norm must be finite and positive")
    sq_norm = (
        grad_weights[0] * grad_weights[0]
        + grad_weights[1] * grad_weights[1]
        + grad_weights[2] * grad_weights[2]
        + grad_weights[3] * grad_weights[3]
        + grad_bias * grad_bias
    )
    raw_norm = math.sqrt(sq_norm)
    if raw_norm <= max_norm or raw_norm == 0.0:
        return (grad_weights, grad_bias, raw_norm, raw_norm, False)

    scale = max_norm / raw_norm
    clipped_w = (
        grad_weights[0] * scale,
        grad_weights[1] * scale,
        grad_weights[2] * scale,
        grad_weights[3] * scale,
    )
    clipped_b = grad_bias * scale
    return (clipped_w, clipped_b, raw_norm, max_norm, True)


class FoulingGradScheduler:
    """Revision-fenced Polyak gradient accumulator for UF membrane flux-decay weights."""

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        cfg = config if config is not None else SchedulerConfig()
        if cfg.polyak_window <= 0:
            raise ValueError("polyak_window must be positive")
        self._config = cfg
        self._membrane_revision: int = 0
        self._step_count: int = 0
        self._cip_stage: int = 0
        self._active_weights: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._active_bias: float = 0.0
        self._polyak_weights: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._polyak_bias: float = 0.0
        self._reset_staged_buffer()

    def _reset_staged_buffer(self) -> None:
        self._staged_batches: int = 0
        self._staged_samples: int = 0
        self._staged_weight_units: int = 0
        self._staged_grad_w_units: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._staged_grad_b_units: int = 0

    @property
    def membrane_revision(self) -> int:
        return self._membrane_revision

    def snapshot(self) -> SchedulerStateSnapshot:
        """Return an immutable snapshot of committed active and Polyak weights."""
        return SchedulerStateSnapshot(
            membrane_revision=self._membrane_revision,
            step_count=self._step_count,
            cip_stage=self._cip_stage,
            active_weights=self._active_weights,
            active_bias=self._active_bias,
            polyak_weights=self._polyak_weights,
            polyak_bias=self._polyak_bias,
        )

    def staged_buffer(self) -> StagedGradBuffer:
        """Inspect currently staged uncommitted micro-batch gradient totals."""
        return StagedGradBuffer(
            membrane_revision=self._membrane_revision,
            staged_batches=self._staged_batches,
            staged_samples=self._staged_samples,
            weight_units=self._staged_weight_units,
            grad_weight_units=self._staged_grad_w_units,
            grad_bias_units=self._staged_grad_b_units,
        )

    def stage_summary(self, summary: MergedFluxSummary) -> StagedGradBuffer:
        """Accumulate a revision-matched fixed-point summary into the staged buffer."""
        if summary.membrane_revision != self._membrane_revision:
            raise StaleRevisionError(
                f"Cannot stage summary for revision {summary.membrane_revision}; "
                f"active revision is {self._membrane_revision}"
            )
        if summary.sample_count == 0 or summary.weight_units <= 0:
            return self.staged_buffer()

        self._staged_batches += 1
        self._staged_samples += summary.sample_count
        self._staged_weight_units += summary.weight_units
        self._staged_grad_w_units = (
            self._staged_grad_w_units[0] + summary.grad_weight_units[0],
            self._staged_grad_w_units[1] + summary.grad_weight_units[1],
            self._staged_grad_w_units[2] + summary.grad_weight_units[2],
            self._staged_grad_w_units[3] + summary.grad_weight_units[3],
        )
        self._staged_grad_b_units += summary.grad_bias_units
        return self.staged_buffer()

    def discard_staged(self) -> int:
        """Discard uncommitted micro-batch gradients and return dropped batch count."""
        dropped = self._staged_batches
        self._reset_staged_buffer()
        return dropped

    def commit_step(
        self,
        next_revision: int,
        cip_stage: int | None = None,
    ) -> GradStepReceipt:
        """Apply norm-clipped CIP-decayed step and Polyak averaging from staged gradients."""
        if next_revision <= self._membrane_revision:
            raise ValueError(
                f"next_revision ({next_revision}) must exceed active revision "
                f"({self._membrane_revision})"
            )
        from_rev = self._membrane_revision
        stage_to_use = self._cip_stage if cip_stage is None else max(0, cip_stage)
        lr = compute_cip_learning_rate(
            self._config.base_learning_rate,
            self._config.cip_decay_rate,
            stage_to_use,
        )

        if self._staged_samples == 0 or self._staged_weight_units <= 0:
            self._membrane_revision = next_revision
            self._cip_stage = stage_to_use
            self._reset_staged_buffer()
            return GradStepReceipt(
                from_revision=from_rev,
                to_revision=next_revision,
                step_count=self._step_count,
                effective_lr=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                samples_consumed=0,
                snapshot=self.snapshot(),
            )

        denom = Decimal(self._staged_weight_units)
        mean_gw = (
            float(Decimal(self._staged_grad_w_units[0]) / denom),
            float(Decimal(self._staged_grad_w_units[1]) / denom),
            float(Decimal(self._staged_grad_w_units[2]) / denom),
            float(Decimal(self._staged_grad_w_units[3]) / denom),
        )
        mean_gb = float(Decimal(self._staged_grad_b_units) / denom)

        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = clip_gradient_vector(
            mean_gw,
            mean_gb,
            self._config.max_grad_norm,
        )

        new_active_w = (
            self._active_weights[0] - lr * clipped_w[0],
            self._active_weights[1] - lr * clipped_w[1],
            self._active_weights[2] - lr * clipped_w[2],
            self._active_weights[3] - lr * clipped_w[3],
        )
        new_active_b = self._active_bias - lr * clipped_b

        next_step = self._step_count + 1
        eff_n = min(next_step, self._config.polyak_window)
        alpha = 1.0 / float(eff_n)
        beta = 1.0 - alpha
        new_polyak_w = (
            beta * self._polyak_weights[0] + alpha * new_active_w[0],
            beta * self._polyak_weights[1] + alpha * new_active_w[1],
            beta * self._polyak_weights[2] + alpha * new_active_w[2],
            beta * self._polyak_weights[3] + alpha * new_active_w[3],
        )
        new_polyak_b = beta * self._polyak_bias + alpha * new_active_b

        consumed = self._staged_samples
        self._active_weights = new_active_w
        self._active_bias = new_active_b
        self._polyak_weights = new_polyak_w
        self._polyak_bias = new_polyak_b
        self._step_count = next_step
        self._cip_stage = stage_to_use
        self._membrane_revision = next_revision
        self._reset_staged_buffer()

        return GradStepReceipt(
            from_revision=from_rev,
            to_revision=next_revision,
            step_count=next_step,
            effective_lr=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            samples_consumed=consumed,
            snapshot=self.snapshot(),
        )

    def rollback_to(
        self,
        snapshot: SchedulerStateSnapshot,
        fence_revision: int,
    ) -> int:
        """Atomically restore checkpoint weights under `fence_revision` and discard staged gradients."""
        dropped_batches = self.discard_staged()
        self._active_weights = snapshot.active_weights
        self._active_bias = snapshot.active_bias
        self._polyak_weights = snapshot.polyak_weights
        self._polyak_bias = snapshot.polyak_bias
        self._step_count = snapshot.step_count
        self._cip_stage = snapshot.cip_stage
        self._membrane_revision = fence_revision
        return dropped_batches
