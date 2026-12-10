"""Preference pair construction (best-of-N continuation pairing).

A preference task locks the *current* and *reference* weight versions that are
live at creation time (pinned, reference-counted snapshots in the
:class:`~dpo_coordinator.store.WeightRegistry`).  Training steps, reference
syncs and weight PUTs therefore never block on an open preference task and
never change the weights a task scores against; closing the task releases the
pins and the unreferenced old arrays become garbage.

Workers stream two kinds of chunks, in any order and in arbitrarily split
micro-batches:

* a **prefix** chunk (shared per prompt, or attached to one candidate);
* **continuation** chunks carrying at least one valid (mask==1) position,
  addressed by a contiguous per-candidate ``seq_index`` starting at 0.

Every chunk is scored immediately against the locked weights and then
discarded: only scalar score accumulators and content fingerprints are
retained, which keeps memory bounded even when all continuations of a
4096x64 / 512-prompt / 3-candidate / length-256 workload arrive before the
prefixes (well inside a 128 MiB container).

Candidate score (total valid positions counted over the *whole* reply,
prefix plus continuation)::

    score(c) = beta * (S_cur(prefix + continuation_c)
                       - S_ref(prefix + continuation_c)) / n_valid_total

Once all continuation indices ``0..k-1`` of a candidate have arrived it is
complete.  Per prompt, completed candidates are ordered by score descending
with candidate id ascending as the tie-breaker; the head and tail are then
paired repeatedly, and a pair is selected only when the score difference
reaches the threshold.

Retransmission of an identical chunk (same fingerprint) is counted once;
the same (prompt, candidate, index) with different content is a conflict and
the whole micro-batch is rejected with the prior state untouched.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np

from .math_core import Reply, reply_fingerprint, reply_scores_both
from .store import (
    ConflictError,
    NotFoundError,
    StateError,
    ValidationError,
    _finite_number,
    _first,
    normalize_pair_id,
    parse_reply,
)

PREFIX_INDEX = -1

_PROMPT_KEYS = ("prompt_id", "pid", "prompt")
_CAND_KEYS = ("candidate_id", "cid", "candidate")
_IDX_KEYS = ("seq_index", "index", "position", "idx")
_KIND_KEYS = ("kind", "part", "type")
_REPLY_KEYS = ("reply", "data", "content", "sequence")
_PREFIX_KINDS = {"prefix", "pref", "p"}
_CONT_KINDS = {"continuation", "cont", "continue", "suffix", "c"}

# Hard safety bound so abandoned/open tasks cannot pin weight versions and
# grow bookkeeping without limit; normal workloads stay far below it.
MAX_OPEN_TASKS = 1024


def _id_sort_key(cid: Any):
    """Deterministic cross-type ordering: ints before strings, each ascending."""
    if isinstance(cid, int):
        return (0, cid)
    return (1, cid)


def _nonneg_index(raw: Any, what: str) -> int:
    if isinstance(raw, bool):
        raise ValidationError(f"{what} must not be a boolean")
    if isinstance(raw, int):
        idx = raw
    elif isinstance(raw, float) and np.isfinite(raw) and raw.is_integer():
        idx = int(raw)
    else:
        raise ValidationError(f"{what} must be a non-negative integer")
    if idx < 0:
        raise ValidationError(f"{what} must be a non-negative integer")
    return idx


# ---------------------------------------------------------------------------
# Item parsing
# ---------------------------------------------------------------------------

def parse_pref_item(raw: Any, v_size: int, d_size: int) -> dict:
    """Normalize one JSON micro-batch item into validated fields."""
    if not isinstance(raw, dict):
        raise ValidationError("each preference item must be a JSON object")

    prompt_raw = _first(raw, _PROMPT_KEYS)
    if prompt_raw is None:
        raise ValidationError("preference item requires prompt_id")
    prompt_key = normalize_pair_id(prompt_raw)

    cand_raw = _first(raw, _CAND_KEYS)
    cand_key = None if cand_raw is None else normalize_pair_id(cand_raw)

    kind = _first(raw, _KIND_KEYS)
    kind = kind.lower() if isinstance(kind, str) else kind
    is_prefix = kind in _PREFIX_KINDS or (
        isinstance(raw.get("prefix"), (dict, list)) and raw.get("prefix") is not None
    )
    if kind is not None and not is_prefix and kind not in _CONT_KINDS:
        raise ValidationError(f"unknown chunk kind {kind!r} (use prefix/continuation)")

    # Locate the reply payload (explicit wrapper or inline h/tokens/mask).
    if isinstance(raw.get("prefix"), (dict, list)):
        reply_raw = raw["prefix"]
        is_prefix = True
    elif isinstance(raw.get("continuation"), (dict, list)):
        reply_raw = raw["continuation"]
        is_prefix = False
    else:
        reply_raw = _first(raw, _REPLY_KEYS)
        if reply_raw is None:
            reply_raw = raw  # inline reply fields

    reply = parse_reply(reply_raw, v_size, d_size,
                        f"prompt {prompt_raw} candidate {cand_raw}")
    n_valid = int(np.count_nonzero(np.asarray(reply.mask)))
    if n_valid == 0:
        raise ValidationError(
            f"prompt {prompt_raw} candidate {cand_raw}: chunk must contain at "
            "least one valid (mask==1) position"
        )

    idx_raw = _first(raw, _IDX_KEYS)
    if is_prefix:
        if idx_raw is not None:
            if isinstance(idx_raw, bool) or idx_raw != -1:
                raise ValidationError("prefix chunk uses seq_index -1 (or omit seq_index)")
        idx = PREFIX_INDEX
    else:
        if idx_raw is None:
            raise ValidationError("continuation chunk requires seq_index >= 0")
        idx = _nonneg_index(idx_raw, "seq_index")
        if cand_key is None:
            raise ValidationError("continuation chunk requires candidate_id")

    where = f"prompt {prompt_raw}" + ("" if cand_raw is None else f" candidate {cand_raw}")
    return {
        "prompt_key": prompt_key,
        "prompt_id": prompt_raw,
        "candidate_key": cand_key,
        "candidate_id": cand_raw,
        "index": idx,
        "is_prompt_prefix": is_prefix and cand_key is None,
        "reply": reply,
        "fingerprint": reply_fingerprint(reply),
        "n_valid": n_valid,
        "where": where,
    }


# ---------------------------------------------------------------------------
# Candidate / prompt bookkeeping
# ---------------------------------------------------------------------------

def _new_candidate(cand_id: Any, cand_key: Any) -> dict:
    return {
        "candidate_id": cand_id,
        "key": cand_key,
        "chunks": {},            # seq_index -> fingerprint (-1 = prefix)
        "score_cur": 0.0,
        "score_ref": 0.0,
        "n_valid": 0,
        "complete": False,
        "score": None,
    }


def _recompute_candidate(cand: dict, beta: float) -> None:
    cont_indices = [i for i in cand["chunks"] if i >= 0]
    k = len(cont_indices)
    # A candidate is complete only when its prefix and every continuation
    # index 0..k-1 has been received (indices may arrive in any order).
    complete = (
        PREFIX_INDEX in cand["chunks"]
        and k > 0
        and sorted(cont_indices) == list(range(k))
    )
    cand["complete"] = complete
    if complete and cand["n_valid"] > 0:
        cand["score"] = float(
            beta * (cand["score_cur"] - cand["score_ref"]) / cand["n_valid"]
        )
    else:
        cand["score"] = None


def select_pairs(candidates: list[dict], threshold: float) -> tuple[list[dict], list]:
    """Pair head vs tail over completed candidates; keep diffs >= threshold.

    Ordering: score descending, candidate id ascending on ties.  Each
    candidate participates in at most one pair; with an odd count the middle
    candidate stays unpaired.
    """
    done = [c for c in candidates if c["complete"]]
    ordered = sorted(done, key=lambda c: (-c["score"], _id_sort_key(c["key"])))
    pairs: list[dict] = []
    lo, hi = 0, len(ordered) - 1
    while lo < hi:
        head, tail = ordered[lo], ordered[hi]
        diff = float(head["score"] - tail["score"])
        if diff >= threshold:
            pairs.append({
                "winner_candidate_id": head["candidate_id"],
                "loser_candidate_id": tail["candidate_id"],
                "winner_score": head["score"],
                "loser_score": tail["score"],
                "score_diff": diff,
            })
        lo += 1
        hi -= 1
    if len(ordered) % 2 == 1:
        unpaired = [ordered[len(ordered) // 2]["candidate_id"]]
    else:
        unpaired = []
    return pairs, unpaired


# ---------------------------------------------------------------------------
# Micro-batch transaction
# ---------------------------------------------------------------------------

class PrefBatchTx:
    """Stages one micro-batch; merges into the task only after all checks."""

    def __init__(self, manager: "PreferenceManager", task: dict):
        self.manager = manager
        self.task = task
        self.w_cur = manager.registry.get(task["cur_version"])
        self.w_ref = manager.registry.get(task["ref_version"])
        self.staged: list[dict] = []
        self.local_fp: dict[tuple, bytes] = {}
        self.accepted = 0
        self.duplicates = 0

    def _slot(self, pkey: Any, ckey: Any) -> dict:
        return self.task["prompts"][pkey]["candidates"][ckey]

    def _check_slot(self, pkey: Any, ckey: Any, idx: int, fp: bytes, where: str) -> str:
        """Return 'accepted', 'duplicate' or raise ConflictError."""
        slot = self._slot(pkey, ckey)
        existing = slot["chunks"].get(idx)
        if existing is not None:
            if existing == fp:
                return "duplicate"
            raise ConflictError(
                f"{where}: chunk index {idx} was already received with different "
                "content; retransmission must be identical (state preserved)"
            )
        local = self.local_fp.get((pkey, ckey, idx))
        if local is not None:
            if local == fp:
                return "duplicate"
            raise ConflictError(f"{where}: duplicate chunk index {idx} with "
                                "conflicting content inside the same batch")
        return "accepted"

    def add(self, item: dict) -> None:
        task = self.task
        pkey = item["prompt_key"]
        prompt = task["prompts"].get(pkey)
        if prompt is None:
            raise ValidationError(
                f"prompt_id {item['prompt_id']!r} is not declared in task {task['id']!r}"
            )
        ckey = item["candidate_key"]
        if ckey is not None and ckey not in prompt["candidates"]:
            raise ValidationError(
                f"candidate_id {item['candidate_id']!r} is not declared for "
                f"prompt {item['prompt_id']!r}"
            )
        fp = item["fingerprint"]
        idx = item["index"]

        if item["is_prompt_prefix"]:
            # A prompt-level prefix fans out to every candidate.  Two such
            # items in the same batch share the batch-local key (-1, None);
            # an identical second copy is a duplicate, a different one a
            # conflict.  Candidate-specific prefixes are checked per slot.
            local_key = (pkey, None, PREFIX_INDEX)
            local = self.local_fp.get(local_key)
            if local is not None:
                if local != fp:
                    raise ConflictError(
                        f"{item['where']}: conflicting prompt-level prefix "
                        "inside the same batch (state preserved)"
                    )
                self.duplicates += 1
                return
            statuses = [self._check_slot(pkey, ck, PREFIX_INDEX, fp, item["where"])
                        for ck in prompt["cand_keys"]]
            if all(s == "duplicate" for s in statuses):
                self.local_fp[local_key] = fp
                self.duplicates += 1
                return
            self.local_fp[local_key] = fp
        else:
            assert ckey is not None
            if self._check_slot(pkey, ckey, idx, fp, item["where"]) == "duplicate":
                self.duplicates += 1
                return

        # Score once against the locked weights; raw hidden vectors are dropped.
        s_cur, s_ref, n_valid = reply_scores_both(self.w_cur, self.w_ref, item["reply"])
        if n_valid != item["n_valid"]:  # defensive: parser already counted
            n_valid = item["n_valid"]
        if not item["is_prompt_prefix"]:
            self.local_fp[(pkey, ckey, idx)] = fp
        self.staged.append({**item, "score_cur": s_cur, "score_ref": s_ref})
        self.accepted += 1

    def commit(self) -> None:
        task = self.task
        for st in self.staged:
            pkey = st["prompt_key"]
            prompt = task["prompts"][pkey]
            if st["is_prompt_prefix"]:
                target_keys = prompt["cand_keys"]
                idx = PREFIX_INDEX
            else:
                target_keys = [st["candidate_key"]]
                idx = st["index"]
            for ck in target_keys:
                cand = prompt["candidates"][ck]
                if idx in cand["chunks"]:
                    # Another candidate in a shared-prefix fan-out already had it.
                    continue
                cand["chunks"][idx] = st["fingerprint"]
                cand["score_cur"] += st["score_cur"]
                cand["score_ref"] += st["score_ref"]
                cand["n_valid"] += st["n_valid"]
        for prompt in task["prompts"].values():
            for cand in prompt["candidates"].values():
                _recompute_candidate(cand, task["beta"])
        task["batch_count"] += 1
        task["accepted_chunks"] += self.accepted
        task["duplicate_chunks"] += self.duplicates


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class PreferenceManager:
    def __init__(self, registry) -> None:
        self.registry = registry
        self.tasks: dict[str, dict] = {}

    # -- task lifecycle -----------------------------------------------------

    def create_task(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ValidationError("request body must be a JSON object")
        beta = body.get("beta", body.get("beta_scale"))
        threshold = body.get("threshold", body.get("margin", body.get("min_margin")))
        if beta is None:
            raise ValidationError("preference task requires a positive 'beta'")
        if threshold is None:
            raise ValidationError("preference task requires a non-negative 'threshold'")
        beta = float(beta)
        threshold = float(threshold)
        if not _finite_number(beta) or beta <= 0:
            raise ValidationError("beta must be a finite number > 0")
        if not _finite_number(threshold) or threshold < 0:
            raise ValidationError("threshold must be a finite number >= 0")
        if not self.registry.initialized():
            raise StateError("initialize V x D weights before creating a preference task",
                             code="weights_not_initialized")
        if sum(1 for t in self.tasks.values() if not t["closed"]) >= MAX_OPEN_TASKS:
            raise StateError(f"too many open preference tasks (limit {MAX_OPEN_TASKS})",
                             code="too_many_tasks")

        prompts_raw = body.get("prompts")
        prompts: list[dict] = []
        if isinstance(prompts_raw, list) and prompts_raw:
            for p in prompts_raw:
                if not isinstance(p, dict):
                    raise ValidationError("each prompts entry must be an object")
                pid = _first(p, _PROMPT_KEYS)
                cids = p.get("candidate_ids", p.get("candidates", p.get("cids")))
                if pid is None or cids is None:
                    raise ValidationError("each prompt needs prompt_id and candidate_ids")
                prompts.append({"prompt_id": pid, "candidate_ids": cids})
        else:
            pids = body.get("prompt_ids", body.get("prompts_ids"))
            cids = body.get("candidate_ids", body.get("candidates"))
            if not isinstance(pids, list) or not pids:
                raise ValidationError(
                    "preference task requires 'prompts' or non-empty 'prompt_ids'"
                )
            if not isinstance(cids, list) or not cids:
                raise ValidationError("shared form requires non-empty 'candidate_ids'")
            prompts = [{"prompt_id": pid, "candidate_ids": cids} for pid in pids]

        v_size, d_size = self.registry.cur.shape
        task_prompts: dict[Any, dict] = {}
        prompt_keys: list[Any] = []
        prompt_map: dict[Any, Any] = {}
        for p in prompts:
            pkey = normalize_pair_id(p["prompt_id"])
            if pkey in task_prompts:
                raise ValidationError(f"duplicate prompt_id in task: {p['prompt_id']!r}")
            if not isinstance(p["candidate_ids"], list) or len(p["candidate_ids"]) < 2:
                raise ValidationError(
                    f"prompt {p['prompt_id']!r} must declare at least two candidate ids"
                )
            cand_keys: list[Any] = []
            cand_map: dict[Any, Any] = {}
            candidates: dict[Any, dict] = {}
            for cid in p["candidate_ids"]:
                ckey = normalize_pair_id(cid)
                if ckey in cand_map:
                    raise ValidationError(
                        f"duplicate candidate_id {cid!r} in prompt {p['prompt_id']!r}"
                    )
                cand_map[ckey] = cid
                cand_keys.append(ckey)
                candidates[ckey] = _new_candidate(cid, ckey)
            task_prompts[pkey] = {
                "prompt_id": p["prompt_id"],
                "cand_keys": cand_keys,
                "cand_map": cand_map,
                "candidates": candidates,
            }
            prompt_keys.append(pkey)
            prompt_map[pkey] = p["prompt_id"]

        tid = body.get("task_id", body.get("id"))
        if tid is not None:
            if not isinstance(tid, str) or not tid.strip():
                raise ValidationError("task_id must be a non-empty string")
            tid = tid.strip()
            if tid in self.tasks:
                raise ConflictError(f"task_id {tid!r} already exists")
        else:
            tid = "pt_" + uuid.uuid4().hex[:16]

        cur_version, ref_version = self.registry.pin_live()
        task = {
            "id": tid,
            "beta": beta,
            "threshold": threshold,
            "V": int(v_size),
            "D": int(d_size),
            "cur_version": cur_version,
            "ref_version": ref_version,
            "prompts": task_prompts,
            "prompt_keys": prompt_keys,
            "prompt_map": prompt_map,
            "batch_count": 0,
            "accepted_chunks": 0,
            "duplicate_chunks": 0,
            "closed": False,
            "created_at": time.time(),
            "closed_at": None,
        }
        self.tasks[tid] = task
        return self.task_public(task, detailed=False)

    # -- ingestion ----------------------------------------------------------

    def _require_open(self, tid: str) -> dict:
        task = self.tasks.get(tid)
        if task is None:
            raise NotFoundError(f"no preference task with id {tid!r}")
        if task["closed"]:
            raise NotFoundError(f"preference task {tid!r} is closed")
        return task

    def ingest_json(self, tid: str, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ValidationError("request body must be a JSON object")
        items = body.get("items", body.get("chunks", body.get("data", body.get("batch"))))
        if items is None and isinstance(body.get("item"), dict):
            items = [body["item"]]
        if not isinstance(items, list) or not items:
            raise ValidationError("preference micro-batch requires a non-empty 'items' list")
        task = self._require_open(tid)
        tx = PrefBatchTx(self, task)
        for raw in items:
            item = parse_pref_item(raw, task["V"], task["D"])
            tx.add(item)
        tx.commit()
        return self._ingest_payload(task, tx)

    def ingest_binary_stream(self, tid: str, reader) -> dict:
        from .binary import read_dpc2_header, read_dpc2_items

        task = self._require_open(tid)
        dtype, num_items = read_dpc2_header(reader)
        if num_items <= 0:
            raise ValidationError("binary preference batch contains zero items")
        tx = PrefBatchTx(self, task)
        for item in read_dpc2_items(reader, dtype, num_items, task["V"], task["D"]):
            tx.add(item)
        tx.commit()
        return self._ingest_payload(task, tx)

    def _ingest_payload(self, task: dict, tx: PrefBatchTx) -> dict:
        complete = self._complete_prompt_ids(task)
        return {
            "task_id": task["id"],
            "accepted": tx.accepted,
            "duplicates": tx.duplicates,
            "batch_count": task["batch_count"],
            "accepted_chunks": task["accepted_chunks"],
            "duplicate_chunks": task["duplicate_chunks"],
            "complete_prompt_count": len(complete),
            "complete_prompt_ids": complete,
        }

    # -- queries ------------------------------------------------------------

    def _complete_prompt_ids(self, task: dict) -> list:
        out = []
        for pkey in task["prompt_keys"]:
            prompt = task["prompts"][pkey]
            if all(c["complete"] for c in prompt["candidates"].values()):
                out.append(prompt["prompt_id"])
        return out

    def list_tasks(self) -> dict:
        return {"ok": True, "tasks": [self.task_public(t, detailed=False)
                                      for t in self.tasks.values()]}

    def get_task(self, tid: str, prompt_filter: Any = None) -> dict:
        task = self.tasks.get(tid)
        if task is None:
            raise NotFoundError(f"no preference task with id {tid!r}")
        return self.task_public(task, detailed=True, prompt_filter=prompt_filter)

    def close_task(self, tid: str) -> dict:
        task = self._require_open(tid)
        self.registry.release(task["cur_version"], task["ref_version"])
        task["closed"] = True
        task["closed_at"] = time.time()
        return {"ok": True, **self.task_public(task, detailed=False), "released": True}

    def reset(self) -> None:
        for task in self.tasks.values():
            if not task["closed"]:
                self.registry.release(task["cur_version"], task["ref_version"])
                task["closed"] = True
                task["closed_at"] = time.time()
        self.tasks.clear()

    # -- serialization ------------------------------------------------------

    def _prompt_public(self, prompt: dict, beta: float, threshold: float) -> dict:
        candidates = []
        for ckey in prompt["cand_keys"]:
            cand = prompt["candidates"][ckey]
            candidates.append({
                "candidate_id": cand["candidate_id"],
                "prefix_received": PREFIX_INDEX in cand["chunks"],
                "received_indices": sorted(i for i in cand["chunks"] if i >= 0),
                "n_valid": cand["n_valid"],
                "complete": cand["complete"],
                "score": cand["score"],
                "score_cur": cand["score_cur"],
                "score_ref": cand["score_ref"],
            })
        pairs, unpaired = select_pairs(list(prompt["candidates"].values()), threshold)
        all_done = all(c["complete"] for c in prompt["candidates"].values())
        return {
            "prompt_id": prompt["prompt_id"],
            "candidate_ids": [prompt["cand_map"][k] for k in prompt["cand_keys"]],
            "complete": all_done,
            "candidates": candidates,
            "selected_pairs": pairs if all_done else [],
            "unpaired_candidate_ids": unpaired if all_done else [],
        }

    def task_public(self, task: dict, *, detailed: bool, prompt_filter: Any = None) -> dict:
        n_cands = sum(len(p["cand_keys"]) for p in task["prompts"].values())
        complete_prompts = self._complete_prompt_ids(task)
        payload = {
            "ok": True,
            "task_id": task["id"],
            "status": "closed" if task["closed"] else "open",
            "beta": task["beta"],
            "threshold": task["threshold"],
            "V": task["V"],
            "D": task["D"],
            "prompt_count": len(task["prompt_keys"]),
            "candidate_count": n_cands,
            "batch_count": task["batch_count"],
            "accepted_chunks": task["accepted_chunks"],
            "duplicate_chunks": task["duplicate_chunks"],
            "complete_prompt_count": len(complete_prompts),
            "complete_prompt_ids": complete_prompts,
            "created_at": task["created_at"],
            "closed_at": task["closed_at"],
        }
        if detailed:
            if prompt_filter is None:
                pkeys = task["prompt_keys"]
            else:
                fkey = normalize_pair_id(prompt_filter)
                if fkey not in task["prompts"]:
                    raise NotFoundError(f"prompt {prompt_filter!r} not in task {task['id']!r}")
                pkeys = [fkey]
            payload["prompts"] = [
                self._prompt_public(task["prompts"][k], task["beta"], task["threshold"])
                for k in pkeys
            ]
        return payload
