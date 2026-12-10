#!/usr/bin/env python3
"""Scale / memory verification for the preference-pair builder.

Task-statement scenario:

* weights V x D = 4096 x 64;
* 512 prompts, 3 candidates per prompt, each continuation length 256;
* every continuation is delivered *before* any prefix (the worst ordering for
  a naive server that buffers hidden vectors);
* service memory must stay under the 128 MiB container limit.

Raw continuation payload alone is 512 * 3 * 256 * 64 * 4 bytes = 96 MiB, plus
512 prefixes of the same length (32 MiB) = 128 MiB.  The server therefore
must score every chunk on arrival and retain only scalar accumulators and
small fingerprints; this script streams DPC2 binary micro-batches and
samples ``GET /debug/rss`` after each one.

The script independently recomputes candidate scores from the same wire
values and cross-checks the server's scores and selected pairs.

Usage:
    python3 tests/verify_pref_scale.py
    python3 tests/verify_pref_scale.py --quick
    python3 tests/verify_pref_scale.py --base-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dpo_client import DPOClient, spawn_server, stop_server  # noqa: E402
from dpo_coordinator.binary import encode_pref_items  # noqa: E402
from dpo_coordinator.math_core import Reply, reply_scores_both  # noqa: E402

LIMIT_MIB = 128
MIB = 1024 * 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--prompts", type=int, default=512)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=24,
                    help="chunks per DPC2 micro-batch")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.prompts, args.candidates, args.length = 32, 3, 64
        args.dim, args.vocab, args.batch = 32, 256, 12

    n_p, n_c, tlen, d, v, bsz = (args.prompts, args.candidates, args.length,
                                 args.dim, args.vocab, args.batch)
    print(f"[pref-scale] V={v} D={d} prompts={n_p} candidates={n_c} "
          f"cont_len={tlen} batch={bsz} beta={args.beta} threshold={args.threshold}")
    cont_bytes = n_p * n_c * tlen * d * 4
    pref_bytes = n_p * tlen * d * 4
    print(f"[pref-scale] continuation payload {cont_bytes / MIB:.1f} MiB + "
          f"prefix payload {pref_bytes / MIB:.1f} MiB (limit {LIMIT_MIB} MiB)")

    proc = None
    if args.base_url:
        client = DPOClient(args.base_url, timeout=3600)
        client.health()
        print(f"[info] external server {args.base_url}")
    else:
        proc, client, log_path = spawn_server()
        print(f"[info] spawned server log {log_path}")

    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    try:
        rng_w = np.random.default_rng(777)
        w0 = rng_w.normal(0.0, 0.02, size=(v, d)).astype(np.float64)
        client.put_weights(w0.tolist())

        tid = client.create_pref_task({
            "beta": args.beta, "threshold": args.threshold,
            "prompt_ids": list(range(n_p)),
            "candidate_ids": list(range(n_c)),
        })["task_id"]
        rng = np.random.default_rng(424242)

        # Independent reference state: per (prompt, candidate) score accumulators.
        ref_cur = np.zeros((n_p, n_c), dtype=np.float64)
        ref_ref = np.zeros((n_p, n_c), dtype=np.float64)
        ref_nval = np.zeros((n_p, n_c), dtype=np.int64)
        ref_pref_cur = np.zeros(n_p, dtype=np.float64)
        ref_pref_ref = np.zeros(n_p, dtype=np.float64)
        ref_pref_nval = np.zeros(n_p, dtype=np.int64)

        def chunk_reply():
            h = rng.normal(0.0, 1.0, size=(tlen, d)).astype(np.float32)
            tokens = rng.integers(0, v, size=tlen).astype(np.int64)
            mask = np.ones(tlen, dtype=np.uint8)
            return Reply(h=h, tokens=tokens, mask=mask)

        def send_binary(items):
            wire = encode_pref_items(items, dtype="<f4")
            return client.send_pref_binary(tid, wire), len(wire)

        peak_maxrss = 0
        peak_rss = 0
        t0 = time.time()

        # Phase 1: ALL continuations first, candidate-major so prefixes lag.
        cont_items = []
        for p in range(n_p):
            for c in range(n_c):
                r = chunk_reply()
                cont_items.append({
                    "prompt_id": p, "candidate_id": c, "is_prefix": False,
                    "seq_index": 0, "reply": r,
                })
                s_cur, s_ref, nv = reply_scores_both(w0, w0, r)
                ref_cur[p, c] += s_cur
                ref_ref[p, c] += s_ref
                ref_nval[p, c] += nv

        n_chunks = 0
        for start in range(0, len(cont_items), bsz):
            info, wire_len = send_binary(cont_items[start:start + bsz])
            n_chunks += info["accepted"]
            rss = client.rss()
            peak_maxrss = max(peak_maxrss, int(rss["maxrss_kb"]))
            peak_rss = max(peak_rss, int(rss["rss_kb"]))
            if (start // bsz) % 16 == 0:
                print(f"  cont {min(start + bsz, len(cont_items)):5d}/{len(cont_items)} "
                      f"wire={wire_len / MIB:5.2f}MiB rss={rss['rss_kb'] / 1024:6.1f}MiB "
                      f"peak={peak_maxrss / 1024:6.1f}MiB")
        check("all continuation chunks accepted", n_chunks == n_p * n_c, str(n_chunks))
        # Candidates are only complete once their prefix is present too, so
        # with continuations delivered first nothing is finalized yet.
        interim = client.get_pref_task(tid)
        check("no prompt complete before prefixes arrive",
              interim["complete_prompt_count"] == 0)
        no_pairs_yet = all(len(p["selected_pairs"]) == 0 for p in interim["prompts"])
        check("no selected pairs produced before prefixes arrive", no_pairs_yet)

        # Phase 2: prefixes only now.
        pref_items = []
        for p in range(n_p):
            r = chunk_reply()
            pref_items.append({"prompt_id": p, "candidate_id": None,
                               "is_prefix": True, "reply": r})
            s_cur, s_ref, nv = reply_scores_both(w0, w0, r)
            ref_pref_cur[p] += s_cur
            ref_pref_ref[p] += s_ref
            ref_pref_nval[p] += nv
        for start in range(0, len(pref_items), bsz):
            info, _ = send_binary(pref_items[start:start + bsz])
            assert info["accepted"] == len(pref_items[start:start + bsz])
            rss = client.rss()
            peak_maxrss = max(peak_maxrss, int(rss["maxrss_kb"]))
            peak_rss = max(peak_rss, int(rss["rss_kb"]))

        elapsed = time.time() - t0
        print(f"[pref-scale] done in {elapsed:.1f}s; peak VmRSS={peak_rss / 1024:.1f} MiB "
              f"ru_maxrss={peak_maxrss / 1024:.1f} MiB")
        check("peak ru_maxrss under 128 MiB",
              peak_maxrss <= LIMIT_MIB * 1024, f"{peak_maxrss / 1024:.2f} MiB")
        check("sampled VmRSS under 128 MiB",
              peak_rss <= LIMIT_MIB * 1024, f"{peak_rss / 1024:.2f} MiB")

        detail = client.get_pref_task(tid)
        check("all prompts complete", detail["complete_prompt_count"] == n_p,
              str(detail["complete_prompt_count"]))

        # Independent expected scores.
        max_score_diff = 0.0
        pair_mismatches = 0
        total_selected = 0
        for pblock in detail["prompts"]:
            p = pblock["prompt_id"]
            server_scores = {c["candidate_id"]: c["score"] for c in pblock["candidates"]}
            expected = {}
            for c in range(n_c):
                n_total = ref_nval[p, c] + ref_pref_nval[p]
                expected[c] = float(
                    args.beta * ((ref_cur[p, c] + ref_pref_cur[p])
                                 - (ref_ref[p, c] + ref_pref_ref[p])) / n_total
                )
                max_score_diff = max(max_score_diff,
                                     abs(server_scores[c] - expected[c]))
            # expected pairing
            ordered = sorted(expected, key=lambda c: (-expected[c], c))
            exp_pairs = []
            lo, hi = 0, len(ordered) - 1
            while lo < hi:
                diff = expected[ordered[lo]] - expected[ordered[hi]]
                if diff >= args.threshold:
                    exp_pairs.append((ordered[lo], ordered[hi]))
                lo += 1
                hi -= 1
            got = [(x["winner_candidate_id"], x["loser_candidate_id"])
                   for x in pblock["selected_pairs"]]
            total_selected += len(got)
            if got != exp_pairs:
                pair_mismatches += 1
        print(f"[pref-scale] max candidate-score diff vs independent = {max_score_diff:.3e}; "
              f"selected pairs {total_selected}, mismatches {pair_mismatches}")
        check("candidate scores match independent computation (<=1e-6)",
              max_score_diff <= 1e-6, f"maxdiff={max_score_diff:.3e}")
        check("selected pairs match independent pairing", pair_mismatches == 0)

        closed = client.close_pref_task(tid)
        check("close releases pins at scale",
              closed["status"] == "closed" and client.state()["weight_pins"] == 0)

    except Exception:
        import traceback
        traceback.print_exc()
        failures.append("exception")
    finally:
        if proc is not None:
            stop_server(proc)

    print("\n" + ("PREFERENCE SCALE VERIFICATION PASSED" if not failures
                  else f"PREFERENCE SCALE FAILED: {failures}"))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
