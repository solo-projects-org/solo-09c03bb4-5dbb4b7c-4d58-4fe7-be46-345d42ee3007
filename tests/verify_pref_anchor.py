#!/usr/bin/env python3
"""Black-box HTTP verification of the preference-pair builder anchor.

Scenario (from the task statement):

* The in-repo anchor runs first: step 1 is committed with beta=lr=1, leaving
  current W1 and the original reference W0.
* A preference task is created afterwards with beta=1 and threshold 0.2;
  it locks W1 (current) and W0 (reference).
* Step 2 is then committed and the reference is synced -- both must be
  allowed while the preference task is in flight, and must not change the
  weights the task scores against.
* The anchor's *rejected* reply is sent as the prefix.  Candidate ``a`` is
  the anchor's winner segment; candidate ``b`` is the winner segment
  concatenated twice.
* Expected: b wins over a, with candidate scores -0.716890 and -0.477927
  (tolerance 1e-5).

Usage:
    python3 tests/verify_pref_anchor.py
    python3 tests/verify_pref_anchor.py --base-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dpo_client import DPOClient, DPOHTTPError, spawn_server, stop_server  # noqa: E402

ANCHOR_W = [[1000.0, 0.0], [0.0, 0.0]]
CHOSEN = {"h": [[1.0, 2.0], [9.0, 9.0]], "token_ids": [0, 1], "mask": [1, 0]}
REJECTED = {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]}
ANCHOR_PAIR = {"pair_id": 0, "chosen": CHOSEN, "rejected": REJECTED}

WINNER_SEG = {"h": [[1.0, 2.0]], "token_ids": [0], "mask": [1]}
PREFIX = {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]}

SCORE_A = -0.716890
SCORE_B = -0.477927
TOL = 1e-5

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def run(base_url: str | None) -> int:
    proc = None
    if base_url:
        client = DPOClient(base_url)
        client.health()
        print(f"[info] using external server {base_url}")
    else:
        proc, client, log_path = spawn_server()
        print(f"[info] spawned local server, log: {log_path}")

    try:
        client.reset()
        client.put_weights(ANCHOR_W)

        # -- anchor step 1 -------------------------------------------------
        sid1 = client.open_step([0], beta=1.0, lr=1.0)["step_id"]
        client.send_pairs(sid1, [ANCHOR_PAIR])
        c1 = client.commit(sid1)
        w1 = client.get_current_weights()
        check("step1 W[0,1] = 0.5", abs(w1[0][1] - 0.5) < 1e-12, str(w1))
        ref0 = client.request("GET", "/api/v1/weights/reference")["weights"]
        check("reference still initial before task", ref0 == ANCHOR_W)

        # -- create preference task: beta=1, threshold=0.2 ------------------
        task = client.create_pref_task({
            "beta": 1.0,
            "threshold": 0.2,
            "prompt_ids": [0],
            "candidate_ids": ["a", "b"],
        })
        tid = task["task_id"]
        check("task created open with 2 candidates",
              task["status"] == "open" and task["candidate_count"] == 2, str(task))
        check("task echoes beta/threshold", task["beta"] == 1.0 and task["threshold"] == 0.2)

        st = client.state()
        check("state reports one open preference task",
              st.get("preference_tasks_open") == 1 and st.get("weight_pins") == 2, str(
                  (st.get("preference_tasks_open"), st.get("weight_pins"))))

        # -- training step 2 and reference sync are NOT blocked -------------
        sid2 = client.open_step([0], beta=1.0, lr=1.0)["step_id"]
        client.send_pairs(sid2, [ANCHOR_PAIR])
        c2 = client.commit(sid2)
        check("step2 loss ~ 0.213825 with preference task in flight",
              abs(c2["loss"] - 0.213825) <= 1e-5, str(c2["loss"]))
        check("step2 W[0,1] ~ 0.839125", abs(client.get_current_weights()[0][1] - 0.839125) <= 1e-5)
        sync = client.sync_reference()
        check("reference sync allowed while preference task open", sync.get("synced") is True)
        check("weight pins retained after sync", client.state().get("weight_pins") == 2)

        # -- send chunks out of order, continuations BEFORE the prefix ------
        b_seg2 = {"prompt_id": 0, "candidate_id": "b", "kind": "continuation",
                  "seq_index": 1, **WINNER_SEG}
        info = client.send_pref_items(tid, [b_seg2])
        check("continuation accepted before prefix", info["accepted"] == 1, str(info))
        info = client.send_pref_items(tid, [
            {"prompt_id": 0, "candidate_id": "a", "kind": "continuation",
             "seq_index": 0, **WINNER_SEG},
            {"prompt_id": 0, "candidate_id": "b", "kind": "continuation",
             "seq_index": 0, **WINNER_SEG},
        ])
        # Continuations are all in, but completion also needs the prefix.
        check("both index-0 chunks accepted; not complete before prefix",
              info["accepted"] == 2 and info["complete_prompt_count"] == 0, str(info))

        # identical retransmit -> single count
        dup = client.send_pref_items(tid, [b_seg2])
        check("identical retransmit counted as duplicate",
              dup["accepted"] == 0 and dup["duplicates"] == 1, str(dup))

        # prefix arrives last
        pref_item = {"prompt_id": 0, "kind": "prefix", **PREFIX}
        info = client.send_pref_items(tid, [pref_item])
        check("prefix accepted last", info["accepted"] == 1, str(info))

        detail = client.get_pref_task(tid)
        p0 = detail["prompts"][0]
        scores = {c["candidate_id"]: c["score"] for c in p0["candidates"]}
        print(f"  candidate a score = {scores['a']:.8f} (expect {SCORE_A})")
        print(f"  candidate b score = {scores['b']:.8f} (expect {SCORE_B})")
        check("candidate a score ~ -0.716890 (tol 1e-5)",
              abs(scores["a"] - SCORE_A) <= TOL, str(scores["a"]))
        check("candidate b score ~ -0.477927 (tol 1e-5)",
              abs(scores["b"] - SCORE_B) <= TOL, str(scores["b"]))
        check("n_valid counts whole-reply valid positions (a=2, b=3)",
              {c["candidate_id"]: c["n_valid"] for c in p0["candidates"]} == {"a": 2, "b": 3})

        check("exactly one selected pair b wins / a loses",
              len(p0["selected_pairs"]) == 1
              and p0["selected_pairs"][0]["winner_candidate_id"] == "b"
              and p0["selected_pairs"][0]["loser_candidate_id"] == "a",
              str(p0["selected_pairs"]))
        diff = p0["selected_pairs"][0]["score_diff"]
        check("score difference reaches threshold 0.2", diff >= 0.2, str(diff))

        # conflict -> whole batch rejected, state preserved
        bad = {"prompt_id": 0, "candidate_id": "a", "kind": "continuation",
               "seq_index": 0, "h": [[1.0, 2.1]], "token_ids": [0], "mask": [1]}
        try:
            client.send_pref_items(tid, [bad])
            check("conflicting chunk rejected", False)
        except DPOHTTPError as e:
            check("conflicting chunk -> 409 conflict",
                  e.status == 409 and e.payload["error"] == "conflict", str(e))
        again = client.get_pref_task(tid)
        check("scores unchanged after conflict",
              all(abs(c["score"] - scores[c["candidate_id"]]) == 0.0
                  for c in again["prompts"][0]["candidates"]))

        # illegal input -> 400 and state preserved
        try:
            client.send_pref_items(tid, [{
                "prompt_id": 0, "candidate_id": "a", "kind": "continuation",
                "seq_index": 5, "h": [[1.0]], "token_ids": [0], "mask": [1]}])
            check("illegal chunk rejected", False)
        except DPOHTTPError as e:
            check("malformed chunk -> 400 invalid_input",
                  e.status == 400 and e.payload["error"] == "invalid_input", str(e))

        # task list endpoint
        listed = client.list_pref_tasks()
        check("task list contains the open task",
              any(t["task_id"] == tid and t["status"] == "open" for t in listed["tasks"]))

        # close releases pinned old weights
        closed = client.close_pref_task(tid)
        check("close returns closed/released",
              closed["status"] == "closed" and closed.get("released") is True, str(closed))
        check("weight pins released after close", client.state().get("weight_pins") == 0)
        try:
            client.send_pref_items(tid, [pref_item])
            check("ingest after close -> 404", False)
        except DPOHTTPError as e:
            check("ingest after close -> 404 not_found", e.status == 404, str(e))

    except DPOHTTPError as e:
        check("no unexpected HTTP error", False, str(e))
        if proc is not None and log_path.exists():
            print(log_path.read_text(errors="replace")[-4000:], file=sys.stderr)
    finally:
        if proc is not None:
            stop_server(proc)

    print("\n" + ("PREFERENCE ANCHOR VERIFICATION PASSED" if not FAILURES
                  else f"PREFERENCE ANCHOR FAILED: {FAILURES}"))
    return 0 if not FAILURES else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()
    return run(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
