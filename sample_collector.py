"""Collect contrastive (positive/negative) samples during training.

Per `idea.md §2.4`, given a subgoal predictor ĝ(s) and the true subgoal
g*(s_t, s_{t+1}) (== batch['stage_label']):

    correct(s_t) = 1  iff  ĝ(s_t) = g*(s_t)  and  c(s_t) > tau
    P = { s_t | correct = 1 }   (virtual success)
    N = { s_t | correct = 0  and  c(s_t) > tau }   (virtual failure, confident)

Low-confidence samples (c(s_t) <= tau) are dropped from BOTH sets — we
don't want noisy supervision and we don't want to penalize states the
predictor already says "I don't know" about.

This module is pure index bookkeeping plus a contrastive loss helper.
It does not own the predictor or the value head; train.py wires them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class SampleSplit:
    pos_idx: torch.Tensor   # [N_pos] long, indices into the batch
    neg_idx: torch.Tensor   # [N_neg] long
    drop_idx: torch.Tensor  # [N_drop] long, low-confidence (excluded)
    pred_ids: torch.Tensor  # [B] long, ĝ(s_t)
    confidence: torch.Tensor  # [B] float, max softmax prob

    @property
    def n_pos(self) -> int: return int(self.pos_idx.numel())
    @property
    def n_neg(self) -> int: return int(self.neg_idx.numel())
    @property
    def n_drop(self) -> int: return int(self.drop_idx.numel())


def split_batch(
    predictor_logits: torch.Tensor,   # [B, K]
    true_stage_labels: torch.Tensor,  # [B] long
    conf_threshold: float = 0.5,
) -> SampleSplit:
    """Run argmax + softmax on logits, split the batch into P / N / drop."""
    if predictor_logits.ndim != 2:
        raise ValueError(f"logits must be [B, K], got {tuple(predictor_logits.shape)}")
    if predictor_logits.shape[0] != true_stage_labels.shape[0]:
        raise ValueError("logits batch dim != labels batch dim")

    probs = F.softmax(predictor_logits.detach(), dim=-1)
    conf, pred_ids = probs.max(dim=-1)
    correct = pred_ids.eq(true_stage_labels)
    confident = conf > conf_threshold

    pos_mask = correct & confident
    neg_mask = (~correct) & confident
    drop_mask = ~confident

    return SampleSplit(
        pos_idx=pos_mask.nonzero(as_tuple=True)[0],
        neg_idx=neg_mask.nonzero(as_tuple=True)[0],
        drop_idx=drop_mask.nonzero(as_tuple=True)[0],
        pred_ids=pred_ids,
        confidence=conf,
    )


def split_batch_by_correct(
    correct_flags: torch.Tensor,  # [B] long, in {-1, 0, 1}
    sim: Optional[torch.Tensor] = None,  # [B] float, optional
    sim_threshold: float = 0.0,
) -> SampleSplit:
    """Build a SampleSplit from a precomputed correctness flag.

    Used when ĝ(s) comes from a generative subgoal predictor
    (cosmos_predict2.5) and correctness is decided offline by similarity
    between the predicted and true milestone frames (idea.md §2.4 with
    `c(s) > tau` realised as `sim(Î, I) > tau` from the offline pass).

    correct_flags semantics (matches viva_dataset.cosmos_correct):
        1 = positive (predicted milestone matches true milestone)
        0 = negative (mismatch)
       -1 = no signal (no JSONL row for this frame) -> dropped

    sim_threshold > 0 additionally drops samples whose similarity is below
    the threshold from BOTH P and N — useful when the offline JSONL stores
    a continuous sim value and you want a sharper margin than the binary
    `correct` flag captures.
    """
    if correct_flags.ndim != 1:
        raise ValueError(f"correct_flags must be 1-D, got {tuple(correct_flags.shape)}")

    cf = correct_flags.detach().long()
    pos_mask = cf.eq(1)
    neg_mask = cf.eq(0)
    drop_mask = cf.eq(-1)

    if sim is not None and sim_threshold > 0.0:
        if sim.shape != cf.shape:
            raise ValueError("sim shape must match correct_flags shape")
        confident = sim.detach() > sim_threshold
        # Demote low-sim samples from P/N to drop.
        demote = (~confident) & (~drop_mask)
        pos_mask = pos_mask & confident
        neg_mask = neg_mask & confident
        drop_mask = drop_mask | demote

    B = cf.shape[0]
    return SampleSplit(
        pos_idx=pos_mask.nonzero(as_tuple=True)[0],
        neg_idx=neg_mask.nonzero(as_tuple=True)[0],
        drop_idx=drop_mask.nonzero(as_tuple=True)[0],
        # Generative predictor: pred_ids/confidence don't have the
        # K-class meaning. Surface the raw flag and sim instead so
        # downstream logging stays consistent.
        pred_ids=cf,
        confidence=(sim.detach().float() if sim is not None
                    else torch.zeros(B, dtype=torch.float32, device=cf.device)),
    )


def contrastive_hinge_loss(
    values: torch.Tensor,            # [B] V_theta(s_t)
    split: SampleSplit,
    margin: float = 0.2,
) -> torch.Tensor:
    """Pairwise hinge from `idea.md §3.1`:

        L = E_{p in P, n in N} [ max(0, m - (V(s_p) - V(s_n))) ]

    Implemented as a full P x N outer product — fine for typical batch
    sizes (B <= a few hundred). Returns a 0-dim tensor; if either set is
    empty, returns zero on the same device with grad attached to `values`.
    """
    if split.n_pos == 0 or split.n_neg == 0:
        return values.sum() * 0.0  # zero with graph to avoid optimizer hiccups

    v_pos = values.index_select(0, split.pos_idx)  # [P]
    v_neg = values.index_select(0, split.neg_idx)  # [N]
    gap = v_pos.unsqueeze(1) - v_neg.unsqueeze(0)  # [P, N]
    return F.relu(margin - gap).mean()


def info_nce_loss(
    values: torch.Tensor,            # [B]
    split: SampleSplit,
    temperature: float = 0.1,
) -> torch.Tensor:
    """InfoNCE variant from `idea.md §3.2`. One row per positive, with
    all negatives in the denominator. Returns 0 if either set is empty.
    """
    if split.n_pos == 0 or split.n_neg == 0:
        return values.sum() * 0.0

    v_pos = values.index_select(0, split.pos_idx) / temperature  # [P]
    v_neg = values.index_select(0, split.neg_idx) / temperature  # [N]
    # log( exp(v_p) / (exp(v_p) + sum_n exp(v_n)) )
    denom = torch.logsumexp(
        torch.cat([v_pos.unsqueeze(1), v_neg.unsqueeze(0).expand(v_pos.shape[0], -1)], dim=1),
        dim=1,
    )
    return -(v_pos - denom).mean()


# ---------------------------------------------------------------------------
# Optional rolling buffer for cross-batch negatives (helps when a single
# batch is too small or class-imbalanced to give enough P or N samples).
# Stores detached values + ids on CPU; pulls back to device on demand.
# ---------------------------------------------------------------------------

class RollingSampleBuffer:
    def __init__(self, capacity: int = 4096):
        self.capacity = int(capacity)
        self.pos_values: list[float] = []
        self.neg_values: list[float] = []

    def push(self, values: torch.Tensor, split: SampleSplit) -> None:
        v = values.detach().cpu()
        if split.n_pos:
            self.pos_values.extend(v.index_select(0, split.pos_idx.cpu()).tolist())
        if split.n_neg:
            self.neg_values.extend(v.index_select(0, split.neg_idx.cpu()).tolist())
        # FIFO trim
        if len(self.pos_values) > self.capacity:
            self.pos_values = self.pos_values[-self.capacity:]
        if len(self.neg_values) > self.capacity:
            self.neg_values = self.neg_values[-self.capacity:]

    def stats(self) -> dict:
        return {
            "buf_n_pos": len(self.pos_values),
            "buf_n_neg": len(self.neg_values),
            "buf_pos_mean": float(sum(self.pos_values) / max(1, len(self.pos_values))),
            "buf_neg_mean": float(sum(self.neg_values) / max(1, len(self.neg_values))),
        }

    def sample_tensors(
        self, n: Optional[int] = None, device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pos_values, neg_values) as 1-D tensors. Use for a
        deferred contrastive loss across the rolling window.
        """
        pos = torch.tensor(self.pos_values, device=device)
        neg = torch.tensor(self.neg_values, device=device)
        if n is not None:
            if pos.numel() > n:
                pos = pos[torch.randperm(pos.numel(), device=device)[:n]]
            if neg.numel() > n:
                neg = neg[torch.randperm(neg.numel(), device=device)[:n]]
        return pos, neg
