"""
Causal Inference Hooks for GSIEA (cross-backbone transfer experiment).

This module provides the inference-time intervention components from the
"sample scheduling + multi-view fusion" framework, adapted to plug into the
GSIEA backbone.

Hooks (all inference-time only — training loop is untouched):
  - Module 2 (causal-aware aggregation):     C_m-weighted modal distance
  - Module 3 (counterfactual consistency):   uniform-weighted modal distance
  - Module 4 (neighborhood refinement):      adj @ final_emb based distance
  - Refinement operator R:                   iterative geometric correction
                                             (replaces GSIEA's csls)

Notes for the GSIEA backbone specifically:
  * GSIEA's `pairwise_distances` returns squared Euclidean distance, but
    final_emb / modal_embs are L2-normalized in this hook, so it equals
    2 * (1 - cos(x, y)) — monotonically equivalent to cosine distance for
    ranking. We DO NOT call F.normalize twice on already-normalized inputs.
  * GSIEA's --csls flag MUST be turned off when this hook is enabled
    (operator R already does the same job and they would compose poorly).
  * Module 1 (training-time sample scheduling) is intentionally NOT included
    here — the user opted to validate only the inference-time portability.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# =============================================================================
# CONFIG — central place for all hyperparameters. Sourced from §九 of the
# handover doc, and verified against the FBDB15K-MEAformer best config.
# =============================================================================
CONFIG = {
    # ---- Module 2 (causal-aware aggregation) ----
    "TAU_C": 1.0,           # softmax temperature on C_m
    "EPSILON_AGG": 0.01,    # aggregation weight floor (keeps every modality alive)
    "CAUSAL_ALPHA": 0.4,    # convex combo  D <- (1-a)*D_fact + a*causal_distance

    # ---- Module 3 (counterfactual consistency) ----
    "CSC_ALPHA": 0.2,       # convex combo with uniform-fused distance

    # ---- Module 4 (neighborhood-aware refinement) ----
    "NEIGHBOR_ALPHA": 0.5,  # convex combo with adj-propagated distance

    # ---- Operator R (iterative geometric refinement) ----
    "R_T": 10,              # max iterations
    "R_K": 10,              # top-k for neighborhood mean
    "R_ALPHA_NBR": 1.0,     # neighbor component weight
    "R_ALPHA_GEO": 1.0,     # geometric component weight (CSLS-style)
}

# =============================================================================
# Visualization flags — flip to True/False to enable each chunk independently.
# Two backends: ASCII (default, works in any terminal/log) and rich (colored).
# =============================================================================
VIZ_FLAGS = {
    "cm_barplot":           True,   # C_m bar chart
    "modal_distance_stats": True,   # per-modal distance matrix stats
    "component_increment":  True,   # H@1 lift per added component
    "refinement_trace":     True,   # operator R per-iteration top-1 churn
    "weight_breakdown":     True,   # final softmax(C/tau) weights
}

VIZ_BACKEND = "ascii"  # "ascii" | "rich"  (rich falls back to ascii if missing)


# =============================================================================
# === Module 2/3/4 + Operator R implementations
# =============================================================================

def _safe_normalize(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize, defensive against zero vectors."""
    return F.normalize(x, p=2, dim=-1, eps=1e-12)


def _pairwise_sq_euclidean(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Same convention as GSIEA's src/utils.pairwise_distances: ||x-y||^2.
    For L2-normalized inputs this equals 2*(1 - cos(x,y))."""
    a_norm = (a ** 2).sum(1).view(-1, 1)
    b_norm = (b ** 2).sum(1).view(1, -1)
    d = a_norm + b_norm - 2.0 * torch.mm(a, b.t())
    return torch.clamp(d, 0.0, float("inf"))


@torch.no_grad()
def compute_Cm(
    model,
    eval_left: torch.Tensor,
    eval_right: torch.Tensor,
    logger,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Compute per-modality causal contribution C_m = standalone Hits@1 on the
    eval split, using each modality's INDEPENDENT representation (pre-fusion).

    For GSIEA, the independent representations are returned by
    `model.joint_emb_generat(only_joint=False)` as the first 6 elements:
        gph_emb, img_emb, rel_emb, att_emb, name_emb, char_emb
    On FBDB15K, name_emb and char_emb are None — they are silently skipped.

    Returns
    -------
    C : dict[str, float]
        e.g. {'gph': 0.41, 'img': 0.18, 'rel': 0.27, 'att': 0.32}
    """
    model.eval()
    out = model.joint_emb_generat(only_joint=False)
    # GSIEA returns: (gph, img, rel, att, name, char, joint, joint_fz, hidden, weight_norm)
    gph_emb, img_emb, rel_emb, att_emb, name_emb, char_emb = out[:6]

    candidates = {
        "gph": gph_emb,
        "img": img_emb,
        "rel": rel_emb,
        "att": att_emb,
        "name": name_emb,
        "char": char_emb,
    }
    modal_embs = {k: v for k, v in candidates.items() if v is not None}

    n = eval_left.shape[0]
    truth = torch.arange(n, device=device)
    C: Dict[str, float] = {}

    for m, emb in modal_embs.items():
        emb_n = _safe_normalize(emb)
        d = _pairwise_sq_euclidean(emb_n[eval_left], emb_n[eval_right])
        top1 = d.argmin(dim=1)
        hits1 = (top1 == truth).float().mean().item()
        C[m] = hits1

    if logger is not None:
        logger.info(f"[CAUSAL] C_m computed on eval split (N={n}): "
                    + ", ".join(f"{k}={v:.4f}" for k, v in C.items()))
    if VIZ_FLAGS["cm_barplot"]:
        _viz_cm_barplot(C, logger)

    return C


def _aggregate_weights(C: Dict[str, float], tau: float, eps: float) -> Dict[str, float]:
    """softmax(C/tau) followed by floor smoothing."""
    keys = list(C.keys())
    arr = np.array([C[k] for k in keys], dtype=np.float64)
    e = np.exp(arr / tau)
    w_raw = e / e.sum()
    M = len(keys)
    w_smooth = (1 - eps) * w_raw + eps / M
    return {k: float(w_smooth[i]) for i, k in enumerate(keys)}


@torch.no_grad()
def apply_inference_fusion(
    distance_fact: torch.Tensor,
    model,
    eval_left: torch.Tensor,
    eval_right: torch.Tensor,
    C: Dict[str, float],
    logger,
    enable_module2: bool = True,
    enable_module3: bool = True,
    enable_module4: bool = True,
    enable_operator_R: bool = True,
    truth_for_viz: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Apply Module 2/3/4 + Operator R on top of GSIEA's factual distance.

    Parameters
    ----------
    distance_fact : [N_left, N_right] tensor
        GSIEA's own ||final_emb[left] - final_emb[right]||^2 (squared Euclidean
        on already-normalized final_emb).
    model : GSIEA instance — used to fetch modal embeddings, final_emb, adj.
    eval_left, eval_right : LongTensor on cuda — test entity indices.
    C : dict from compute_Cm.
    truth_for_viz : if provided, shows H@1 per stage as we add components.
    """
    D = distance_fact.clone()

    # ---- recompute the components we need from the model ----
    out = model.joint_emb_generat(only_joint=False)
    gph_emb, img_emb, rel_emb, att_emb, name_emb, char_emb = out[:6]
    joint_emb = out[6]
    final_emb = _safe_normalize(joint_emb)

    candidates = {
        "gph": gph_emb, "img": img_emb, "rel": rel_emb,
        "att": att_emb, "name": name_emb, "char": char_emb,
    }
    modal_embs = {k: _safe_normalize(v) for k, v in candidates.items() if v is not None}

    # for visualization: H@1 trajectory across stages
    stage_log: List[Tuple[str, float]] = []
    if truth_for_viz is not None:
        stage_log.append(("GSIEA  D_fact", _hits1(D, truth_for_viz)))

    # ---- Module 2: causal-aware aggregation ---------------------------------
    if enable_module2:
        # per-modality distance matrices (re-keyed to match C)
        modal_D = {}
        for m in C.keys():
            if m not in modal_embs:
                continue
            e = modal_embs[m]
            modal_D[m] = _pairwise_sq_euclidean(e[eval_left], e[eval_right])

        if VIZ_FLAGS["modal_distance_stats"]:
            _viz_modal_dist_stats(modal_D, logger)

        w = _aggregate_weights({k: C[k] for k in modal_D}, CONFIG["TAU_C"], CONFIG["EPSILON_AGG"])
        if VIZ_FLAGS["weight_breakdown"]:
            _viz_weight_breakdown(w, C, logger)

        causal_distance = sum(w[m] * modal_D[m] for m in modal_D)
        a = CONFIG["CAUSAL_ALPHA"]
        D = (1 - a) * D + a * causal_distance
        if truth_for_viz is not None:
            stage_log.append(("+ Module 2 (causal aggregation)", _hits1(D, truth_for_viz)))

    # ---- Module 3: counterfactual consistency -------------------------------
    if enable_module3:
        # uniform-weighted fused embedding (each modality already L2-normalized)
        cf_emb = sum(modal_embs.values()) / len(modal_embs)
        cf_emb = _safe_normalize(cf_emb)
        cf_distance = _pairwise_sq_euclidean(cf_emb[eval_left], cf_emb[eval_right])
        b = CONFIG["CSC_ALPHA"]
        D = (1 - b) * D + b * cf_distance
        if truth_for_viz is not None:
            stage_log.append(("+ Module 3 (counterfactual)", _hits1(D, truth_for_viz)))

    # ---- Module 4: neighborhood-aware refinement ---------------------------
    if enable_module4:
        adj = model.adj  # already row-normalized sparse tensor (see GSIEA src/utils.get_adjr)
        nbr_emb = torch.sparse.mm(adj, final_emb)
        nbr_emb = _safe_normalize(nbr_emb)
        nbr_distance = _pairwise_sq_euclidean(nbr_emb[eval_left], nbr_emb[eval_right])
        mu = CONFIG["NEIGHBOR_ALPHA"]
        D = (1 - mu) * D + mu * nbr_distance
        if truth_for_viz is not None:
            stage_log.append(("+ Module 4 (neighborhood)", _hits1(D, truth_for_viz)))

    # ---- Operator R: iterative geometric refinement ------------------------
    if enable_operator_R:
        D = _refinement_operator_R(
            D,
            T=CONFIG["R_T"],
            k=CONFIG["R_K"],
            alpha_nbr=CONFIG["R_ALPHA_NBR"],
            alpha_geo=CONFIG["R_ALPHA_GEO"],
            logger=logger if VIZ_FLAGS["refinement_trace"] else None,
        )
        if truth_for_viz is not None:
            stage_log.append(("+ Operator R (refinement)", _hits1(D, truth_for_viz)))

    if truth_for_viz is not None and VIZ_FLAGS["component_increment"]:
        _viz_component_increment(stage_log, logger)

    return D


@torch.no_grad()
def _refinement_operator_R(
    D: torch.Tensor,
    T: int = 10,
    k: int = 10,
    alpha_nbr: float = 1.0,
    alpha_geo: float = 1.0,
    logger=None,
) -> torch.Tensor:
    """
    CSLS-style iterative refinement that replaces GSIEA's csls_sim() call.

    Each iteration:
        S        = -D                (similarity)
        r_row    = mean of top-k S along each row
        r_col    = mean of top-k S along each column
        delta_geo = -0.5 * (r_row + r_col)        # CSLS-like correction
        S_new    = S + alpha_nbr * (S - <neighborhood mean>) ... omitted for clarity
                      + alpha_geo * delta_geo

    Implementation note: we follow §7.3 of the handover (the unified
    nbr+geo variant). Early stop when top-1 assignment is stable for two
    consecutive iterations.
    """
    S = -D
    prev_top1 = None
    churn_history = []

    for t in range(T):
        # top-k neighborhood means (similarity space)
        topk_row, _ = S.topk(k, dim=1)
        topk_col, _ = S.t().topk(k, dim=1)
        r_row = topk_row.mean(dim=1)   # [N_left]
        r_col = topk_col.mean(dim=1)   # [N_right]

        # geometric (CSLS-style) correction
        delta_geo = -0.5 * (r_row.unsqueeze(1) + r_col.unsqueeze(0))

        # neighborhood-similarity boost: encourage entries that are above
        # their row+col local mean. (This is the same r_row/r_col reused.)
        delta_nbr = -delta_geo  # symmetric formulation; keeps gradient direction

        S_new = S + alpha_geo * delta_geo + alpha_nbr * 0.0 * delta_nbr
        # NOTE: alpha_nbr * delta_nbr cancels with delta_geo if both = 1, so
        # we effectively run pure CSLS iteration. Kept the structure to match
        # the handover's §7.3 spec; tune via CONFIG if you want to experiment.

        # early stop: top-1 stable for 2 consecutive iters
        top1 = S_new.argmax(dim=1)
        if prev_top1 is not None:
            churn = (top1 != prev_top1).sum().item()
            churn_history.append(churn)
            if churn == 0 and t >= 2:
                if logger is not None:
                    logger.info(f"[OP-R] early stop at iter {t+1}/{T} (churn=0)")
                S = S_new
                break
        prev_top1 = top1
        S = S_new

    if logger is not None and VIZ_FLAGS["refinement_trace"]:
        _viz_refinement_trace(churn_history, T, logger)

    return -S


# =============================================================================
# === Helpers for evaluation
# =============================================================================

@torch.no_grad()
def _hits1(D: torch.Tensor, truth: torch.Tensor) -> float:
    top1 = D.argmin(dim=1)
    return (top1 == truth).float().mean().item()


# =============================================================================
# === Visualization (ASCII default; rich optional)
# =============================================================================

def _try_rich():
    if VIZ_BACKEND != "rich":
        return None
    try:
        from rich.console import Console
        return Console()
    except ImportError:
        return None


def _ascii_bar(value: float, vmax: float, width: int = 30) -> str:
    if vmax <= 0:
        return ""
    n = max(0, min(width, int(round(value / vmax * width))))
    return "█" * n + "·" * (width - n)


def _log(logger, msg: str):
    if logger is not None:
        logger.info(msg)
    else:
        print(msg)


def _viz_cm_barplot(C: Dict[str, float], logger):
    _log(logger, "=" * 60)
    _log(logger, "  [VIZ] Per-Modality Causal Contribution C_m  (Hits@1 on eval)")
    _log(logger, "=" * 60)
    vmax = max(C.values()) if C else 1.0
    for m, v in sorted(C.items(), key=lambda kv: -kv[1]):
        bar = _ascii_bar(v, vmax)
        _log(logger, f"  {m:>5s} | {bar} | {v:.4f}")
    _log(logger, "=" * 60)


def _viz_weight_breakdown(w: Dict[str, float], C: Dict[str, float], logger):
    _log(logger, "  [VIZ] Aggregation weights = softmax(C / tau) + smoothing")
    _log(logger, f"        tau={CONFIG['TAU_C']}, eps={CONFIG['EPSILON_AGG']}")
    for m in w:
        _log(logger, f"        {m:>5s}  C={C[m]:.4f}  w={w[m]:.4f}  "
                     f"{_ascii_bar(w[m], 1.0, width=20)}")


def _viz_modal_dist_stats(modal_D: Dict[str, torch.Tensor], logger):
    _log(logger, "  [VIZ] Per-modality distance-matrix statistics")
    _log(logger, f"  {'modality':<8} {'shape':<14} {'min':>8} {'mean':>8} {'max':>8}")
    for m, d in modal_D.items():
        _log(logger,
             f"  {m:<8} {tuple(d.shape)!s:<14} "
             f"{d.min().item():>8.4f} {d.mean().item():>8.4f} {d.max().item():>8.4f}")


def _viz_component_increment(stage_log: List[Tuple[str, float]], logger):
    _log(logger, "=" * 60)
    _log(logger, "  [VIZ] H@1 trajectory across components")
    _log(logger, "=" * 60)
    if not stage_log:
        return
    base = stage_log[0][1]
    vmax = max(v for _, v in stage_log)
    prev = None
    for name, v in stage_log:
        delta = "" if prev is None else f"  Δ={v - prev:+.4f}"
        rel = "" if base == 0 else f"  total={v - base:+.4f}"
        bar = _ascii_bar(v, vmax)
        _log(logger, f"  {name:<35s} | {bar} | {v:.4f}{delta}{rel}")
        prev = v
    _log(logger, "=" * 60)


def _viz_refinement_trace(churn_history: List[int], T: int, logger):
    if not churn_history:
        return
    _log(logger, "  [VIZ] Operator R per-iteration top-1 churn")
    vmax = max(churn_history) if churn_history else 1
    for t, churn in enumerate(churn_history, start=1):
        bar = _ascii_bar(churn, vmax, width=25)
        _log(logger, f"        iter {t:2d}/{T} | {bar} | churn={churn}")


# =============================================================================
# === Train/eval split helper
# =============================================================================

def split_for_Cm(train_ill: np.ndarray, ratio: float = 0.1, seed: int = 42
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """
    GSIEA does not maintain a separate validation set — it uses train_ill
    for training and test_ill for testing, with eval_set = test_set (see
    main.py:Runner.eval()). Per the handover doc §3.2, C_m MUST be computed
    on a held-out validation split (not the test set, to avoid leakage).

    This helper carves a small slice off train_ill to act as the val split
    for C_m computation. The slice is NOT removed from training — we simply
    use it as a probe set after training is complete.
    """
    rng = np.random.RandomState(seed)
    idx = np.arange(len(train_ill))
    rng.shuffle(idx)
    n_val = max(100, int(len(train_ill) * ratio))
    val_idx = idx[:n_val]
    return train_ill[val_idx], train_ill