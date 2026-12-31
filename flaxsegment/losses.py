"""JAX/Flax loss functions and learning-rate schedules for FlaxSegment.

Supports:
  - `powerset_ce`: 7-class powerset cross-entropy over valid frames
  - `powerset_focal`: focal & overlap-upweighted powerset CE (boosting classes 4,5,6)
  - `powerset_ce_scd`: multi-task powerset loss + binary focal/BCE on dilated
    (±100 ms Gaussian or window) SCD targets + PIT-invariant boundary consistency
  - Optional permutation-invariant powerset loss (`pit_powerset=True`) over all 6
    local speaker-slot permutations of `{0, 1, 2}`
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import optax

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.powerset import POWERSET_MAPPING, POWERSET_PERMUTATION_TABLE


def make_cosine_warmup_schedule(
    *,
    learning_rate: float,
    min_learning_rate: float,
    warmup_steps: int,
    total_steps: int,
) -> optax.Schedule:
    """Linear warmup followed by cosine decay down to `min_learning_rate`."""
    total = max(2, int(total_steps))
    warmup = max(1, min(int(warmup_steps), total // 2))
    # Optax's `decay_steps` is total schedule length (including `warmup_steps`).
    decay_steps = max(warmup + 1, total)
    alpha = float(min_learning_rate) / max(float(learning_rate), 1e-12)
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=float(learning_rate),
        warmup_steps=warmup,
        decay_steps=decay_steps,
        end_value=float(learning_rate) * alpha,
    )


def derive_dilated_scd_targets_jax(
    powerset_targets: jnp.ndarray,
    *,
    dilation_frames: int = 5,
    mode: str = "gaussian",
    sigma: float = 2.0,
) -> jnp.ndarray:
    """Differentiable/JIT-compatible JAX derivation of dilated `(B, T)` SCD targets."""
    bsz, t_len = powerset_targets.shape
    raw = jnp.zeros((bsz, t_len), dtype=jnp.float32)
    if t_len > 1:
        changes = (powerset_targets[:, 1:] != powerset_targets[:, :-1]).astype(jnp.float32)
        raw = raw.at[:, 1:].set(changes)

    if dilation_frames <= 0:
        return raw

    out = raw
    for shift in range(-dilation_frames, dilation_frames + 1):
        if shift == 0:
            continue
        if mode == "gaussian":
            weight = math.exp(-0.5 * (float(shift) / max(float(sigma), 1e-3)) ** 2)
        else:
            weight = 1.0
        if shift > 0:
            shifted = jnp.pad(raw[:, :-shift], ((0, 0), (shift, 0)))
        else:
            s = -shift
            shifted = jnp.pad(raw[:, s:], ((0, 0), (0, s)))
        out = jnp.maximum(out, shifted * weight)
    return out


def _per_frame_powerset_loss(
    log_probs: jnp.ndarray,
    targets: jnp.ndarray,
    class_weights: jnp.ndarray,
    focal_gamma: float,
) -> jnp.ndarray:
    """Compute `(B, T)` per-frame weighted CE or focal loss."""
    one_hot = jax.nn.one_hot(targets, num_classes=log_probs.shape[-1], dtype=log_probs.dtype)
    target_lp = jnp.sum(log_probs * one_hot, axis=-1)  # (B, T), <= 0
    ce = -target_lp
    if focal_gamma > 0.0:
        pt = jnp.exp(jnp.clip(target_lp, -30.0, 0.0))
        modulator = jnp.power(jnp.maximum(1.0 - pt, 1e-6), focal_gamma)
        ce = modulator * ce
    w = class_weights[targets]
    return ce * w


def compute_powerset_loss(
    powerset_log_probs: jnp.ndarray,
    powerset_targets: jnp.ndarray,
    *,
    valid_mask: Optional[jnp.ndarray] = None,
    class_weights: Optional[jnp.ndarray] = None,
    focal_gamma: float = 0.0,
    pit_powerset: bool = False,
) -> jnp.ndarray:
    """Compute canonical or permutation-invariant 7-class powerset loss."""
    if class_weights is None:
        cw = jnp.ones((powerset_log_probs.shape[-1],), dtype=powerset_log_probs.dtype)
    else:
        cw = jnp.asarray(class_weights, dtype=powerset_log_probs.dtype)

    if valid_mask is None:
        mask = jnp.ones(powerset_targets.shape, dtype=powerset_log_probs.dtype)
    else:
        mask = valid_mask.astype(powerset_log_probs.dtype)

    if not pit_powerset:
        per_frame = _per_frame_powerset_loss(
            powerset_log_probs, powerset_targets, cw, focal_gamma
        )
        return jnp.sum(per_frame * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    # Vectorized PIT over all 6 permutations of local speakers {0, 1, 2}
    perm_table = jnp.asarray(POWERSET_PERMUTATION_TABLE, dtype=jnp.int32)  # (6, 7)

    def _loss_for_perm(perm_map: jnp.ndarray) -> jnp.ndarray:
        perm_targets = perm_map[powerset_targets]  # (B, T)
        per_frame = _per_frame_powerset_loss(
            powerset_log_probs, perm_targets, cw, focal_gamma
        )
        denom = jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
        return jnp.sum(per_frame * mask, axis=-1) / denom  # (B,)

    all_perm_losses = jax.vmap(_loss_for_perm)(perm_table)  # (6, B)
    best_per_example = jnp.min(all_perm_losses, axis=0)  # (B,)
    return jnp.mean(best_per_example)


def compute_scd_focal_bce_loss(
    scd_logits: jnp.ndarray,
    scd_targets: jnp.ndarray,
    *,
    valid_mask: Optional[jnp.ndarray] = None,
    focal_gamma: float = 2.0,
    pos_weight: float = 4.0,
) -> jnp.ndarray:
    """Binary focal / weighted BCE loss on soft dilated SCD targets in `[0, 1]`."""
    targets = jnp.clip(scd_targets.astype(scd_logits.dtype), 0.0, 1.0)
    bce = optax.sigmoid_binary_cross_entropy(scd_logits, targets)
    probs = jax.nn.sigmoid(scd_logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    focal = jnp.power(jnp.maximum(1.0 - pt, 1e-6), focal_gamma) if focal_gamma > 0.0 else 1.0
    # Smooth positive weighting proportional to target intensity
    w = 1.0 + (float(pos_weight) - 1.0) * targets
    loss = focal * w * bce
    if valid_mask is None:
        return jnp.mean(loss)
    m = valid_mask.astype(scd_logits.dtype)
    return jnp.sum(loss * m) / jnp.maximum(jnp.sum(m), 1.0)


def compute_pit_boundary_consistency_loss(
    powerset_log_probs: jnp.ndarray,
    scd_logits: jnp.ndarray,
    *,
    valid_mask: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Permutation-invariant boundary consistency between powerset transitions and SCD head.

    Uses `sqrt(sum_k (p_ml[t, k] - p_ml[t-1, k])^2 + 1e-12)`, which is strictly
    invariant to any permutation of the 3 local speaker slots and differentiable
    everywhere without NaN gradients at zero change.
    """
    mapping = jnp.asarray(POWERSET_MAPPING, dtype=powerset_log_probs.dtype)  # (7, 3)
    probs = jnp.exp(powerset_log_probs)
    ml = jnp.matmul(probs, mapping)  # (B, T, 3)

    bsz, t_len, _ = ml.shape
    if t_len <= 1:
        return jnp.asarray(0.0, dtype=powerset_log_probs.dtype)

    diff = ml[:, 1:, :] - ml[:, :-1, :]  # (B, T-1, 3)
    # Safe L2 norm normalized by sqrt(2) (max single speaker swap delta is sqrt(2))
    delta = jnp.sqrt(jnp.sum(jnp.square(diff), axis=-1) + 1e-12) / jnp.sqrt(2.0)
    delta = jnp.clip(delta, 0.0, 1.0)
    delta_full = jnp.pad(delta, ((0, 0), (1, 0)))  # (B, T)

    # Local max-pool over ±2 frames so sharp 1-frame powerset jumps align with smooth SCD peaks
    smooth_delta = delta_full
    for shift, decay in ((-2, 0.5), (-1, 0.8), (1, 0.8), (2, 0.5)):
        if shift > 0:
            sh = jnp.pad(delta_full[:, :-shift], ((0, 0), (shift, 0)))
        else:
            s = -shift
            sh = jnp.pad(delta_full[:, s:], ((0, 0), (0, s)))
        smooth_delta = jnp.maximum(smooth_delta, sh * decay)

    scd_probs = jax.nn.sigmoid(scd_logits)
    sq_err = jnp.square(scd_probs - jax.lax.stop_gradient(smooth_delta))
    if valid_mask is None:
        return jnp.mean(sq_err)
    m = valid_mask.astype(powerset_log_probs.dtype)
    return jnp.sum(sq_err * m) / jnp.maximum(jnp.sum(m), 1.0)


def compute_flaxsegment_loss(
    cfg: FlaxSegmentConfig,
    outputs: Dict[str, jnp.ndarray],
    powerset_targets: jnp.ndarray,
    *,
    valid_mask: Optional[jnp.ndarray] = None,
    scd_targets: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Unified training loss dispatcher for `powerset_ce`, `powerset_focal`, `powerset_ce_scd`."""
    lcfg = cfg.loss
    ps_lp = outputs["powerset_log_probs"]
    scd_lg = outputs["scd_logits"]

    if lcfg.mode == "powerset_ce":
        cw = jnp.ones((7,), dtype=ps_lp.dtype)
        ps_loss = compute_powerset_loss(
            ps_lp,
            powerset_targets,
            valid_mask=valid_mask,
            class_weights=cw,
            focal_gamma=0.0,
            pit_powerset=lcfg.pit_powerset,
        )
        scd_loss = jnp.asarray(0.0, dtype=ps_lp.dtype)
        cons_loss = jnp.asarray(0.0, dtype=ps_lp.dtype)
        total = ps_loss
    elif lcfg.mode == "powerset_focal":
        cw = jnp.asarray(
            [
                lcfg.silence_class_weight,
                lcfg.single_class_weight,
                lcfg.single_class_weight,
                lcfg.single_class_weight,
                lcfg.overlap_class_weight,
                lcfg.overlap_class_weight,
                lcfg.overlap_class_weight,
            ],
            dtype=ps_lp.dtype,
        )
        ps_loss = compute_powerset_loss(
            ps_lp,
            powerset_targets,
            valid_mask=valid_mask,
            class_weights=cw,
            focal_gamma=lcfg.focal_gamma,
            pit_powerset=lcfg.pit_powerset,
        )
        scd_loss = jnp.asarray(0.0, dtype=ps_lp.dtype)
        cons_loss = jnp.asarray(0.0, dtype=ps_lp.dtype)
        total = ps_loss
    elif lcfg.mode == "powerset_ce_scd":
        cw = jnp.asarray(
            [
                lcfg.silence_class_weight,
                lcfg.single_class_weight,
                lcfg.single_class_weight,
                lcfg.single_class_weight,
                lcfg.overlap_class_weight,
                lcfg.overlap_class_weight,
                lcfg.overlap_class_weight,
            ],
            dtype=ps_lp.dtype,
        )
        ps_loss = compute_powerset_loss(
            ps_lp,
            powerset_targets,
            valid_mask=valid_mask,
            class_weights=cw,
            focal_gamma=lcfg.focal_gamma,
            pit_powerset=lcfg.pit_powerset,
        )
        if scd_targets is None:
            scd_tgt = derive_dilated_scd_targets_jax(
                powerset_targets,
                dilation_frames=lcfg.scd_dilation_frames,
                mode=lcfg.scd_target_mode,
                sigma=lcfg.scd_gaussian_sigma,
            )
        else:
            scd_tgt = scd_targets
        scd_loss = compute_scd_focal_bce_loss(
            scd_lg,
            scd_tgt,
            valid_mask=valid_mask,
            focal_gamma=lcfg.scd_focal_gamma,
            pos_weight=lcfg.scd_pos_weight,
        )
        cons_loss = compute_pit_boundary_consistency_loss(
            ps_lp,
            scd_lg,
            valid_mask=valid_mask,
        )
        total = (
            ps_loss
            + float(lcfg.scd_loss_weight) * scd_loss
            + float(lcfg.boundary_consistency_weight) * cons_loss
        )
    else:
        raise ValueError(f"Unsupported loss mode: {lcfg.mode!r}")

    # Frame accuracy metric (canonical)
    preds = jnp.argmax(ps_lp, axis=-1)
    if valid_mask is None:
        acc = jnp.mean((preds == powerset_targets).astype(jnp.float32))
    else:
        m = valid_mask.astype(jnp.float32)
        acc = jnp.sum(((preds == powerset_targets).astype(jnp.float32)) * m) / jnp.maximum(
            jnp.sum(m), 1.0
        )

    metrics = {
        "loss": total,
        "powerset_loss": ps_loss,
        "scd_loss": scd_loss,
        "consistency_loss": cons_loss,
        "powerset_acc": acc,
    }
    return total, metrics
