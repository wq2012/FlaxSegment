"""Pure-NumPy evaluation metrics for speaker segmentation, VAD, OSD, and SCD."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from flaxsegment.powerset import (
    POWERSET_PERMUTATION_TABLE,
    extract_scd,
    powerset_to_probs,
)


def compute_binary_f1(
    pred_bin: np.ndarray,
    true_bin: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute exact binary precision, recall, and F1 over valid frames."""
    p = np.asarray(pred_bin, dtype=np.bool_).reshape(-1)
    t = np.asarray(true_bin, dtype=np.bool_).reshape(-1)
    if mask is not None:
        m = np.asarray(mask, dtype=np.bool_).reshape(-1)
        p = p[m]
        t = t[m]
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & (~t)))
    fn = int(np.sum((~p) & t))
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_powerset_accuracy(
    powerset_log_probs: np.ndarray,
    targets: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
    pit: bool = False,
) -> float:
    """Compute exact frame-level 7-class powerset accuracy (canonical or PIT)."""
    preds = np.argmax(np.asarray(powerset_log_probs), axis=-1)  # (B, T)
    tgts = np.asarray(targets, dtype=np.int32)
    if preds.ndim == 1:
        preds = preds[None, :]
        tgts = tgts[None, :]
    if valid_mask is None:
        mask = np.ones_like(tgts, dtype=np.bool_)
    else:
        mask = np.asarray(valid_mask, dtype=np.bool_)
        if mask.ndim == 1:
            mask = mask[None, :]

    if not pit:
        denom = int(np.sum(mask))
        if denom == 0:
            return 0.0
        return float(np.sum((preds == tgts) & mask)) / float(denom)

    # Best speaker-slot permutation per chunk
    total_correct = 0
    total_valid = 0
    for b in range(preds.shape[0]):
        m_b = mask[b]
        n_b = int(np.sum(m_b))
        if n_b == 0:
            continue
        best_c = 0
        for p_idx in range(POWERSET_PERMUTATION_TABLE.shape[0]):
            perm_t = POWERSET_PERMUTATION_TABLE[p_idx][tgts[b]]
            c = int(np.sum((preds[b] == perm_t) & m_b))
            if c > best_c:
                best_c = c
        total_correct += best_c
        total_valid += n_b
    return float(total_correct) / float(total_valid) if total_valid > 0 else 0.0


def match_change_points(
    pred_times: Sequence[float],
    ref_times: Sequence[float],
    tolerance_sec: float = 0.25,
) -> Dict[str, float]:
    """One-to-one greedy closest-match boundary evaluation at `±tolerance_sec`."""
    preds = sorted(float(t) for t in pred_times)
    refs = sorted(float(t) for t in ref_times)
    used_ref = [False] * len(refs)
    tp = 0
    for pt in preds:
        best_j = -1
        best_err = tolerance_sec + 1e-9
        for j, rt in enumerate(refs):
            if used_ref[j]:
                continue
            err = abs(pt - rt)
            if err <= best_err:
                best_err = err
                best_j = j
        if best_j >= 0:
            used_ref[best_j] = True
            tp += 1
    fp = len(preds) - tp
    fn = len(refs) - tp
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_segmentation_batch(
    powerset_log_probs: np.ndarray,
    scd_logits: np.ndarray,
    powerset_targets: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
    frame_duration_sec: float = 0.02,
    scd_threshold: float = 0.5,
    scd_tolerance_sec: float = 0.25,
) -> Dict[str, float]:
    """Compute canonical validation metrics over a batch of `(B, T)` segmentation predictions.

    Returns:
      Dictionary with:
        - `powerset_acc`: Canonical 7-class frame accuracy
        - `powerset_pit_acc`: Permutation-invariant 7-class frame accuracy
        - `vad_f1`: Frame-level Voice Activity Detection F1
        - `osd_f1`: Frame-level Overlapped Speech Detection F1
        - `scd_f1_250ms`: Speaker Change Detection F1 within ±250 ms
        - `scd_precision_250ms`, `scd_recall_250ms`
    """
    ps_lp = np.asarray(powerset_log_probs, dtype=np.float32)
    scd_lg = np.asarray(scd_logits, dtype=np.float32)
    tgts = np.asarray(powerset_targets, dtype=np.int32)
    if ps_lp.ndim == 2:
        ps_lp = ps_lp[None, ...]
        scd_lg = scd_lg[None, ...]
        tgts = tgts[None, ...]

    mask = (
        np.ones_like(tgts, dtype=np.bool_)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=np.bool_)
    )
    if mask.ndim == 1:
        mask = mask[None, :]

    probs = powerset_to_probs(ps_lp, is_log_probs=True)
    ps_acc = compute_powerset_accuracy(ps_lp, tgts, valid_mask=mask, pit=False)
    ps_pit_acc = compute_powerset_accuracy(ps_lp, tgts, valid_mask=mask, pit=True)

    vad_pred = (1.0 - probs[..., 0]) >= 0.5
    vad_true = tgts > 0
    vad_m = compute_binary_f1(vad_pred, vad_true, mask=mask)

    osd_pred = np.sum(probs[..., 4:7], axis=-1) >= 0.5
    osd_true = tgts >= 4
    osd_m = compute_binary_f1(osd_pred, osd_true, mask=mask)

    total_tp = 0.0
    total_fp = 0.0
    total_fn = 0.0
    for b in range(ps_lp.shape[0]):
        valid_len = int(np.sum(mask[b]))
        if valid_len <= 1:
            continue
        _, pred_ts = extract_scd(
            scd_lg[b, :valid_len],
            is_logits=True,
            frame_duration_sec=frame_duration_sec,
            threshold=scd_threshold,
            min_distance_sec=0.25,
        )
        t_seq = tgts[b, :valid_len]
        ref_idxs = np.nonzero(t_seq[1:] != t_seq[:-1])[0] + 1
        ref_ts = [float(i) * frame_duration_sec for i in ref_idxs]
        m_b = match_change_points(pred_ts, ref_ts, tolerance_sec=scd_tolerance_sec)
        total_tp += m_b["tp"]
        total_fp += m_b["fp"]
        total_fn += m_b["fn"]

    scd_p = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0
        else (1.0 if total_fn == 0 else 0.0)
    )
    scd_r = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) > 0
        else (1.0 if total_fp == 0 else 0.0)
    )
    scd_f1 = 2.0 * scd_p * scd_r / (scd_p + scd_r) if (scd_p + scd_r) > 0 else 0.0

    return {
        "powerset_acc": float(ps_acc),
        "powerset_pit_acc": float(ps_pit_acc),
        "vad_f1": float(vad_m["f1"]),
        "osd_f1": float(osd_m["f1"]),
        "scd_f1_250ms": float(scd_f1),
        "scd_precision_250ms": float(scd_p),
        "scd_recall_250ms": float(scd_r),
    }
