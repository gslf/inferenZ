#!/usr/bin/env python3
"""Prefill / decode benchmark against one `inz serve` instance.

Three requests on /v1/completions (greedy, seeded), reading `timings` and the cache counters of /v1/diag:
  warm    short prompt, 64 tokens       decode speed with the warm-start hot set
  long    fresh 3875-token prompt       prefill speed, then decode speed right after it
  append  the same prompt + ~40 tokens  prefill of a short append (resumes at the checkpoint)
  rewarm  the first request again       is the decode hot set still there? (compare SSD GB and tok/s with warm)
The generated texts are saved, so two runs can be compared for identity (--compare A.json B.json).

  tools/bench_prefill.py --out base.json [-- extra inz serve options]
"""
import argparse, json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPEND = ("\n\n## Summary\n\nThe sections above describe how the engine keeps the dense weights in RAM and reads the routed "
          "experts from the SSD. In short, the three most important ideas are:\n\n1.")


def call(port, path, body=None, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def step(port, name, prompt, ntok):
    c0 = call(port, "/v1/diag")["cache"]
    t0 = time.time()
    r = call(port, "/v1/completions", {"prompt": prompt, "max_tokens": ntok, "temperature": 0, "seed": 1})
    c1 = call(port, "/v1/diag")["cache"]
    t = r["timings"]
    new = t["prompt_n"] - t["prompt_cached"]
    out = {"name": name, "prompt_n": t["prompt_n"], "prefilled": new, "prefill_s": t["prompt_ms"] / 1e3,
           "prefill_tps": t["prompt_per_second"], "gen_n": t["predicted_n"], "decode_tps": t["predicted_per_second"],
           "wall_s": time.time() - t0, "ssd_gb": (c1["bytes_read"] - c0["bytes_read"]) / 1e9,
           "evictions": c1["evictions"] - c0["evictions"], "stall_s": c1["stall_s"] - c0["stall_s"],
           "text": r["choices"][0]["text"], "diag": call(port, "/v1/diag")}
    print(f"{name:7s} prefill {new:5d} tok @ {out['prefill_tps']:7.1f} tok/s ({out['prefill_s']:6.1f} s)  decode {out['gen_n']:3d} tok @ "
          f"{out['decode_tps']:5.2f} tok/s  SSD {out['ssd_gb']:6.2f} GB  evictions {out['evictions']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--prompt", default=str(ROOT / "tools/bench_prefill_prompt.txt"))
    ap.add_argument("--bin", default=str(ROOT / "inz"))
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("serve", nargs="*", help="extra options for inz serve (after --)")
    a = ap.parse_args()
    if a.compare:
        x, y = (json.load(open(p)) for p in a.compare)
        ok = True
        for s, t in zip(x["steps"], y["steps"]):
            same = s["text"] == t["text"]
            ok &= same
            print(f"{s['name']:7s} text {'identical' if same else 'DIFFERENT'}  prefill {s['prefill_tps']:.1f} -> {t['prefill_tps']:.1f} tok/s  "
                  f"decode {s['decode_tps']:.2f} -> {t['decode_tps']:.2f} tok/s  SSD {s['ssd_gb']:.2f} -> {t['ssd_gb']:.2f} GB")
        sys.exit(0 if ok else 1)
    if subprocess.run(["pgrep", "-x", "inz"], capture_output=True).returncode == 0:
        sys.exit("an inz process is already running: only one fits in RAM")
    tmp = tempfile.mkdtemp(prefix="inzbench")
    hot = os.path.join(tmp, "scores")       # a copy: the run must not change the real warm-start file
    src = Path.home() / ".cache/inferenz/qwen3.8-flash-next-q4q8.inz.gguf.123643334656.scores"
    if src.exists(): shutil.copy(src, hot)
    log = open(os.path.join(tmp, "serve.log"), "w")
    srv = subprocess.Popen([a.bin, "serve", "--port", str(a.port), "--hotlist", hot, *a.serve], cwd=ROOT, stderr=log, stdout=log)
    try:
        for _ in range(1200):
            try: call(a.port, "/health", timeout=2); break
            except Exception:
                if srv.poll() is not None: sys.exit(f"inz serve exited, see {log.name}")
                time.sleep(0.5)
        long = open(a.prompt).read()
        steps = [step(a.port, "warm", "Write a short poem about the sea.\n", a.tokens),
                 step(a.port, "long", long, a.tokens),
                 step(a.port, "append", long + APPEND, a.tokens),
                 step(a.port, "rewarm", "Write a short poem about the sea.\n", a.tokens)]
        res = {"args": a.serve, "steps": steps}
        if a.out: json.dump(res, open(a.out, "w"), indent=1)
    finally:
        srv.send_signal(signal.SIGINT)
        try: srv.wait(120)
        except subprocess.TimeoutExpired: srv.kill()
        print(f"server log: {log.name}")


if __name__ == "__main__":
    main()
