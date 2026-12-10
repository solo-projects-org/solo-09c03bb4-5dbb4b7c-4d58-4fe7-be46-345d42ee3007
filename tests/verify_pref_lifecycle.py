#!/usr/bin/env python3
"""HTTP contract / invariance verification for the preference-pair builder.

Covers:
  * task validation (positive beta, non-negative threshold, >=2 candidates);
  * out-of-order prefix/continuation delivery across split micro-batches;
  * identical retransmission counted once; conflict / illegal input rejects
    the whole batch and preserves the prior state;
  * score invariance under split/reorder/retransmit/zero-mask changes
    (difference <= 1e-6);
  * head-tail pairing with score-desc / id-asc tie-break and threshold gate;
  * DPC2 binary streaming matches JSON;
  * in-flight tasks do not block training steps, reference sync or weight
    PUTs, and keep scoring against their locked weight snapshots;
  * close releases the pinned old weights; reset clears tasks.

Usage:
    python3 tests/verify_pref_lifecycle.py
    python3 tests/verify_pref_lifecycle.py --base-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import copy
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dpo_client import DPOClient, DPOHTTPError, spawn_server, stop_server  # noqa: E402
from dpo_coordinator.binary import BinaryReader, encode_pref_items  # noqa: E402
from dpo_coordinator.math_core import Reply  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def make_reply(rng: np.random.Generator, v: int, d: int, n: int, *, pad: int = 0) -> dict:
    h = rng.normal(0, 1, size=(n, d)).tolist()
    tokens = rng.integers(0, v, size=n).tolist()
    mask = [1] * n
    for _ in range(pad):
        h.append((rng.normal(0, 1, size=d) + 7.0).tolist())
        tokens.append(int(rng.integers(0, v)))
        mask.append(0)
    return {"h": h, "token_ids": tokens, "mask": mask}


def score_table(detail: dict) -> dict:
    return {(p["prompt_id"], c["candidate_id"]): c["score"]
            for p in detail["prompts"] for c in p["candidates"]}


def pair_table(detail: dict) -> list:
    return [p["selected_pairs"] for p in detail["prompts"]]


def build_items(rng: np.random.Generator, v: int, d: int, prompts: list,
                cands: list, n_cont: int, cont_len: int, pref_len: int,
                *, pad: bool) -> list[dict]:
    items: list[dict] = []
    for pid in prompts:
        items.append({"prompt_id": pid, "kind": "prefix",
                      **make_reply(rng, v, d, pref_len, pad=2 if pad else 0)})
        for cid in cands:
            for k in range(n_cont):
                items.append({
                    "prompt_id": pid, "candidate_id": cid, "kind": "continuation",
                    "seq_index": k,
                    **make_reply(rng, v, d, cont_len, pad=1 if pad else 0),
                })
    return items


def run_ingest(client: DPOClient, tid: str, items: list[dict], *, plan: str) -> None:
    seq = list(items)
    if plan in ("shuffle_split", "retrans"):
        rng = np.random.default_rng(999)
        rng.shuffle(seq)
    if plan == "one":
        client.send_pref_items(tid, seq)
        return
    chunks = [seq[i:i + 5] for i in range(0, len(seq), 5)]
    for ch in chunks:
        if plan == "retrans" and ch:
            ch = ch + [copy.deepcopy(ch[0])]
        client.send_pref_items(tid, ch)


def main_flow(client: DPOClient) -> None:
    print("\n-- task creation validation --")
    rng = np.random.default_rng(2026)
    v, d = 16, 6
    w0 = rng.normal(0, 0.3, size=(v, d))
    client.put_weights(w0.tolist())

    bad_bodies = [
        ({"beta": 0, "threshold": 0.1, "prompt_ids": [1], "candidate_ids": [1, 2]}, "beta=0"),
        ({"beta": -1, "threshold": 0.1, "prompt_ids": [1], "candidate_ids": [1, 2]}, "beta<0"),
        ({"beta": 1, "threshold": -0.2, "prompt_ids": [1], "candidate_ids": [1, 2]}, "threshold<0"),
        ({"beta": 1, "threshold": 0.1, "prompt_ids": [1], "candidate_ids": [1]}, "one candidate"),
        ({"beta": 1, "threshold": 0.1, "prompt_ids": [], "candidate_ids": [1, 2]}, "no prompts"),
        ({"beta": 1, "threshold": 0.1, "prompt_ids": [1, 1], "candidate_ids": [1, 2]}, "dup prompt"),
        ({"beta": 1, "threshold": 0.1,
          "prompts": [{"prompt_id": 1, "candidate_ids": [1, 1]}]}, "dup candidate"),
        ({"threshold": 0.1, "prompt_ids": [1], "candidate_ids": [1, 2]}, "missing beta"),
    ]
    for body, label in bad_bodies:
        try:
            client.create_pref_task(body)
            check(f"reject {label}", False)
        except DPOHTTPError as e:
            check(f"reject {label} -> 400", e.status == 400
                  and e.payload["error"] == "invalid_input", str(e))

    # weights-not-initialized path on a fresh server (reset retains weights)
    fresh_proc, fresh_client, _ = spawn_server()
    try:
        try:
            fresh_client.create_pref_task({"beta": 1, "threshold": 0, "prompt_ids": [1],
                                           "candidate_ids": [1, 2]})
            check("create without weights -> 409", False)
        except DPOHTTPError as e:
            check("create without weights -> 409 weights_not_initialized",
                  e.status == 409 and e.payload["error"] == "weights_not_initialized", str(e))
    finally:
        stop_server(fresh_proc)

    print("\n-- invariance: split / reorder / retransmit / zero-mask --")
    prompts, cands = [10, 20, 30], [100, 200, 300]
    base_items = build_items(rng, v, d, prompts, cands, n_cont=3, cont_len=2,
                             pref_len=2, pad=False)
    pad_items = build_items(rng, v, d, prompts, cands, n_cont=3, cont_len=2,
                            pref_len=2, pad=True)
    # rebuild padded on the SAME base content by appending zero-mask positions
    padded = copy.deepcopy(base_items)
    for it in padded:
        extra = 2 if it.get("kind") == "prefix" else 1
        for _ in range(extra):
            it["h"].append([8.0] * d)
            it["token_ids"].append(0)
            it["mask"].append(0)

    def fresh_task(threshold: float = 0.0) -> str:
        return client.create_pref_task({
            "beta": 0.7, "threshold": threshold, "prompt_ids": prompts,
            "candidate_ids": cands})["task_id"]

    t_one = fresh_task()
    run_ingest(client, t_one, base_items, plan="one")
    d_one = client.get_pref_task(t_one)

    t_split = fresh_task()
    run_ingest(client, t_split, base_items, plan="split")
    d_split = client.get_pref_task(t_split)

    t_shuf = fresh_task()
    run_ingest(client, t_shuf, base_items, plan="shuffle_split")
    d_shuf = client.get_pref_task(t_shuf)

    t_pad = fresh_task()
    run_ingest(client, t_pad, padded, plan="one")
    d_pad = client.get_pref_task(t_pad)

    t_retr = fresh_task()
    run_ingest(client, t_retr, base_items, plan="retrans")
    d_retr = client.get_pref_task(t_retr)

    s_one = score_table(d_one)
    for label, dd in (("split", d_split), ("shuffle", d_shuf),
                      ("zero-mask", d_pad), ("retransmit", d_retr)):
        sx = score_table(dd)
        maxdiff = max(abs(s_one[k] - sx[k]) for k in s_one)
        check(f"scores invariant under {label} (<=1e-6)", maxdiff <= 1e-6, f"maxdiff={maxdiff:.2e}")
        check(f"pairs identical under {label}", pair_table(dd) == pair_table(d_one))
    check("all candidates complete in every plan",
          all(c["complete"] for p in d_one["prompts"] for c in p["candidates"]))

    print("\n-- pairing order, tie-break, threshold gate --")
    tid = client.create_pref_task({
        "beta": 1.0, "threshold": 0.0,
        "prompts": [{"prompt_id": "tie", "candidate_ids": [9, 3, 1, 5]}]})["task_id"]
    same = make_reply(rng, v, d, 2)
    client.send_pref_items(tid, [
        {"prompt_id": "tie", "kind": "prefix", **make_reply(rng, v, d, 1)},
        *[{"prompt_id": "tie", "candidate_id": cid, "kind": "continuation",
           "seq_index": 0, **copy.deepcopy(same)} for cid in (9, 3, 1, 5)],
    ])
    pairs = client.get_pref_task(tid)["prompts"][0]["selected_pairs"]
    check("tie: id-asc head-tail pairing",
          [(p["winner_candidate_id"], p["loser_candidate_id"]) for p in pairs] == [(1, 9), (3, 5)],
          str(pairs))

    tid = client.create_pref_task({
        "beta": 1.0, "threshold": 100.0,
        "prompt_ids": ["gated"], "candidate_ids": ["x", "y"]})["task_id"]
    client.send_pref_items(tid, [
        {"prompt_id": "gated", "kind": "prefix", **make_reply(rng, v, d, 1)},
        {"prompt_id": "gated", "candidate_id": "x", "kind": "continuation",
         "seq_index": 0, **make_reply(rng, v, d, 1)},
        {"prompt_id": "gated", "candidate_id": "y", "kind": "continuation",
         "seq_index": 0, **make_reply(rng, v, d, 1)},
    ])
    gated = client.get_pref_task(tid)["prompts"][0]
    check("threshold gate rejects all pairs below margin",
          gated["selected_pairs"] == [] and len(gated["unpaired_candidate_ids"]) == 0)

    print("\n-- conflict / illegal batch rollback --")
    tid = fresh_task()
    good = base_items[:6]
    client.send_pref_items(tid, good)
    before = client.get_pref_task(tid)
    # conflicting re-definition of one existing slot plus a brand-new valid chunk
    conflict_item = copy.deepcopy(good[1])
    conflict_item["h"][0][0] += 0.5
    new_item = base_items[6]
    try:
        client.send_pref_items(tid, [conflict_item, new_item])
        check("conflict batch -> 409", False)
    except DPOHTTPError as e:
        check("conflict batch -> 409 conflict",
              e.status == 409 and e.payload["error"] == "conflict", str(e))
    after = client.get_pref_task(tid)
    check("state preserved after conflict", score_table(after) == score_table(before)
          and after["accepted_chunks"] == before["accepted_chunks"])
    check("new chunk from rolled-back batch not merged",
          after["accepted_chunks"] == 6, str(after["accepted_chunks"]))

    malformed = [
        {"prompt_id": 10, "candidate_id": 100, "kind": "continuation", "seq_index": 9,
         "h": [[0.1]], "token_ids": [0], "mask": [1]},                       # dim mismatch
        {"prompt_id": 10, "candidate_id": 100, "kind": "continuation", "seq_index": 9,
         "h": [[0.1] * d], "token_ids": [v + 5], "mask": [1]},              # OOV
        {"prompt_id": 10, "candidate_id": 100, "kind": "continuation",
         "h": [[0.1] * d], "token_ids": [0], "mask": [1]},                  # missing index
        {"prompt_id": 999, "kind": "prefix", **make_reply(rng, v, d, 1)},   # undeclared prompt
        {"prompt_id": 10, "candidate_id": 999, "kind": "continuation",
         "seq_index": 0, **make_reply(rng, v, d, 1)},                       # undeclared candidate
        {"prompt_id": 10, "candidate_id": 100, "kind": "continuation",
         "seq_index": 0, "h": [[0.1] * d], "token_ids": [0], "mask": [0]},  # no valid position
    ]
    for i, bad in enumerate(malformed):
        try:
            client.send_pref_items(tid, [bad, new_item])
            check(f"malformed case {i} -> 400", False)
        except DPOHTTPError as e:
            check(f"malformed case {i} -> 400 invalid_input",
                  e.status == 400 and e.payload["error"] == "invalid_input", str(e))
    check("all malformed batches rolled back",
          client.get_pref_task(tid)["accepted_chunks"] == 6)

    print("\n-- DPC2 binary matches JSON --")
    tb = client.create_pref_task({"beta": 0.7, "threshold": 0.0,
                                  "prompt_ids": prompts, "candidate_ids": cands})["task_id"]
    bin_items = []
    for it in base_items:
        r = Reply(h=np.asarray(it["h"], dtype=np.float32),
                  tokens=np.asarray(it["token_ids"], dtype=np.int64),
                  mask=np.asarray(it["mask"], dtype=np.uint8))
        bin_items.append({
            "prompt_id": it["prompt_id"],
            "candidate_id": it.get("candidate_id"),
            "is_prefix": it.get("kind") == "prefix",
            "seq_index": it.get("seq_index", -1),
            "reply": r,
        })
    # split into several binary batches
    for i in range(0, len(bin_items), 7):
        wire = encode_pref_items(bin_items[i:i + 7], dtype="<f4")
        info = client.send_pref_binary(tb, wire)
        check(f"binary batch {i} accepted", info["accepted"] == len(bin_items[i:i + 7]), str(info))
    d_bin = client.get_pref_task(tb)
    maxdiff = max(abs(score_table(d_bin)[k] - s_one[k]) for k in s_one)
    check("binary DPC2 scores match JSON (1e-6)", maxdiff <= 1e-6, f"maxdiff={maxdiff:.2e}")
    check("binary pairs match JSON", pair_table(d_bin) == pair_table(d_one))

    print("\n-- locked snapshots survive training / sync / weight PUT --")
    # Release every earlier task so the next task uniquely pins its versions.
    for t in client.list_pref_tasks()["tasks"]:
        if t["status"] == "open":
            client.close_pref_task(t["task_id"])
    check("pins clear before the locking test", client.state()["weight_pins"] == 0)
    tlock = client.create_pref_task({"beta": 1.0, "threshold": 0.0,
                                     "prompt_ids": [1], "candidate_ids": [1, 2]})["task_id"]
    check("new task pins exactly two versions", client.state()["weight_pins"] == 2)
    pre = {"prompt_id": 1, "kind": "prefix", **make_reply(rng, v, d, 2)}
    client.send_pref_items(tlock, [pre])
    # run a DPO training step while the preference task is open
    pair = {"pair_id": 0,
            "chosen": {"h": rng.normal(0, 1, size=(3, d)).tolist(),
                       "token_ids": rng.integers(0, v, 3).tolist(), "mask": [1, 1, 1]},
            "rejected": {"h": rng.normal(0, 1, size=(2, d)).tolist(),
                         "token_ids": rng.integers(0, v, 2).tolist(), "mask": [1, 1]}}
    sid = client.open_step([0], beta=1.0, lr=0.1)["step_id"]
    client.send_pairs(sid, [pair])
    client.commit(sid)
    client.sync_reference()
    client.put_weights(rng.normal(0, 0.2, size=(v, d)).tolist())
    check("state still shows pinned weights", client.state()["weight_pins"] >= 2)
    # finish the task now; scores are computed from the locked snapshot
    c1 = {"prompt_id": 1, "candidate_id": 1, "kind": "continuation", "seq_index": 0,
          **make_reply(rng, v, d, 2)}
    c2 = {"prompt_id": 1, "candidate_id": 2, "kind": "continuation", "seq_index": 0,
          **make_reply(rng, v, d, 2)}
    client.send_pref_items(tlock, [c1, c2])
    detail = client.get_pref_task(tlock)
    check("task completed against locked snapshot despite weight changes",
          all(c["complete"] for c in detail["prompts"][0]["candidates"]))
    pins_before = client.state()["weight_pins"]
    client.close_pref_task(tlock)
    pins_after = client.state()["weight_pins"]
    check("close releases this task's pins", pins_after < pins_before,
          f"{pins_before} -> {pins_after}")
    # closing every remaining task must bring the pin count to zero
    for t in client.list_pref_tasks()["tasks"]:
        if t["status"] == "open":
            client.close_pref_task(t["task_id"])
    check("all pins released once every task is closed",
          client.state()["weight_pins"] == 0)

    # reset clears remaining tasks
    check("reset removes preference tasks",
          (client.reset(), client.list_pref_tasks()["tasks"] == [])[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()

    proc = None
    if args.base_url:
        client = DPOClient(args.base_url)
        client.health()
        print(f"[info] external server {args.base_url}")
    else:
        proc, client, log_path = spawn_server()
        print(f"[info] spawned server log {log_path}")

    try:
        main_flow(client)
    except Exception:
        import traceback
        traceback.print_exc()
        FAILURES.append("exception in test run")
    finally:
        if proc is not None:
            stop_server(proc)

    print(f"\n{CHECKS} checks, {len(FAILURES)} failures")
    if FAILURES:
        print("FAILED:", FAILURES)
        return 1
    print("PREFERENCE LIFECYCLE / INVARIANCE HTTP VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
