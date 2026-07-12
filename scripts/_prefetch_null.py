import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import countledger_probe as P
P._ipv4()
import ledger_v_gpu as LG
a = json.load(open("research/cp0_null_assignment.json"))["assignment"]
yt = lambda v: f"https://www.youtube.com/watch?v={v}"
spans = []
for qid, e in a.items():
    if not e.get("null_eligible"): continue
    for ps in e.get("per_span_null", []) or []:
        spans.append((ps["null_youtube_id"], float(ps["null_span"][0]), float(ps["null_span"][1])))
ok = fail = cached = 0; t0 = time.time()
for i, (vid, x0, x1) in enumerate(spans):
    fn = os.path.join(LG.VID_CACHE, f"{vid}_{int(x0)}_{int(x1)}_probe.mp4")
    if os.path.exists(fn): cached += 1; continue
    p = LG.download_section(vid, yt(vid), x0, x1, tag="_probe")
    ok += 1 if p else 0; fail += 0 if p else 1
    if (i+1) % 40 == 0:
        print(f"[prefetch] {i+1}/{len(spans)} cached={cached} ok={ok} fail={fail} ({time.time()-t0:.0f}s)", flush=True)
print(f"[prefetch] DONE {len(spans)} spans: cached={cached} newly_ok={ok} fail={fail} cov={((cached+ok)/max(len(spans),1)):.3f}", flush=True)
