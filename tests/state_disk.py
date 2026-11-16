#!/usr/bin/env python3
"""States on disk: a restart and a change of conversation must not read a prompt again, and must not change
what the model writes.

Two conversations, A and B, each a long system block and a growing list of messages with a short changing message at
the end (the shape an agent harness sends). Greedy, so texts can be compared.

  1. server 1: A turn 1, B turn 1, A turn 2 (A's state comes back from disk), then stop
  2. server 2: A turn 3 (after a restart), B turn 2
     then conversation C, three turns that carry the model's own replies: the reply of turn 2 is read while idle
  3. server 3, --state-dir off --no-read-ahead: the same requests, for the reference texts

Passes when the marked requests reuse most of their prompt. The texts are compared and printed, but a difference
does not fail the test: where a prompt is split into chunks changes the numbers slightly, with or without these
features, and a greedy text can take another turn (measured: the same prompt read from token 1764 or from token 1818
on a server with neither feature gives two different sentences).

  tests/state_disk.py [--port 8098] [--tokens 24]
"""
import argparse, json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def call(port, path, body=None, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def system_text(seed):
    para = ("Rule %d of project %s: every change is small, tested and explained. Read the file before editing it, "
            "run the tests after, and report exactly what you observed, never what you expected to observe.\n")
    return "You are a careful assistant working on project %s.\n" % seed + "".join(para % (i, seed) for i in range(40))


def conversation(seed, turns):
    msgs = [{"role": "system", "content": system_text(seed)}]
    for i in range(turns):
        if i:
            msgs.append({"role": "assistant", "content": f"Noted, step {i} of {seed} is done."})
        msgs.append({"role": "user", "content": f"Step {i + 1} for {seed}: name one colour, one animal and one city, "
                                                 f"then say which step this is."})
    msgs.append({"role": "user", "content": f"[state] step={turns}; project={seed}. Answer in one short sentence."})
    return msgs


def chain(server, ntok):
    """Three turns of conversation C, each carrying the model's own earlier replies."""
    msgs = [{"role": "system", "content": system_text("gamma")}]
    out = []
    for i in range(3):
        msgs.append({"role": "user", "content": f"Turn {i + 1}: name one more fruit, in one short sentence."})
        r = server.ask(f"C turn {i + 1}", msgs + [{"role": "user", "content": f"[state] turn={i + 1}."}], ntok)
        out.append(r)
        msgs.append({"role": "assistant", "content": r["text"]})
    return out


class Server:
    def __init__(self, port, hot, extra):
        self.port = port
        self.log = open(os.path.join(os.path.dirname(hot), "serve.log"), "a")
        self.p = subprocess.Popen([str(ROOT / "inz"), "serve", "--port", str(port), "--hotlist", hot, "--effort", "none",
                                   *extra], cwd=ROOT, stderr=self.log, stdout=self.log)
        for _ in range(600):
            try:
                call(port, "/health", timeout=2)
                return
            except Exception:
                if self.p.poll() is not None:
                    raise SystemExit("inz serve stopped at start; see " + self.log.name)
                time.sleep(1)
        raise SystemExit("inz serve did not start")

    def ask(self, name, msgs, ntok):
        r = call(self.port, "/v1/chat/completions", {"messages": msgs, "max_tokens": ntok, "temperature": 0, "seed": 1})
        t = r["timings"]
        out = {"name": name, "prompt_n": t["prompt_n"], "cached": t["prompt_cached"], "prompt_s": t["prompt_ms"] / 1e3,
               "text": r["choices"][0]["message"].get("content") or ""}
        print(f"  {name:22s} prompt {out['prompt_n']:5d}  reused {out['cached']:5d}  read in {out['prompt_s']:6.1f} s", flush=True)
        return out

    def stop(self):
        self.p.send_signal(signal.SIGINT)
        try:
            self.p.wait(timeout=180)
        except subprocess.TimeoutExpired:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--tokens", type=int, default=24)
    a = ap.parse_args()
    if subprocess.run(["pgrep", "-x", "inz"], capture_output=True).returncode == 0:
        raise SystemExit("another inz is running: only one fits in memory")
    tmp = tempfile.mkdtemp(prefix="inz-state-")
    hot = os.path.join(tmp, "scores")
    src = Path.home() / ".cache/inferenz/qwen3.8-flash-next-q4q8.inz.gguf.123643334656.scores"
    if src.exists():
        shutil.copy(src, hot)
    states = os.path.join(tmp, "states")
    got, ref = {}, {}
    try:
        print("server 1 (states on disk)")
        s = Server(a.port, hot, ["--state-dir", states])
        try:
            got["A1"] = s.ask("A turn 1", conversation("alpha", 1), a.tokens)
            got["B1"] = s.ask("B turn 1", conversation("beta", 1), a.tokens)
            got["A2"] = s.ask("A turn 2 (back to A)", conversation("alpha", 2), a.tokens)
            d1 = call(a.port, "/v1/diag")["disk_states"]
        finally:
            s.stop()
        print("server 2 (after a restart)")
        s = Server(a.port, hot, ["--state-dir", states])
        try:
            got["A3"] = s.ask("A turn 3 (restarted)", conversation("alpha", 3), a.tokens)
            got["B2"] = s.ask("B turn 2", conversation("beta", 2), a.tokens)
            d2 = call(a.port, "/v1/diag")["disk_states"]
            got_c = chain(s, a.tokens)
            ahead = call(a.port, "/v1/diag")["read_ahead"]
        finally:
            s.stop()
        print("server 3 (reference, no states on disk)")
        s = Server(a.port, hot, ["--state-dir", "off", "--no-read-ahead"])
        try:
            for key, seed, turns in (("A1", "alpha", 1), ("B1", "beta", 1), ("A2", "alpha", 2), ("A3", "alpha", 3), ("B2", "beta", 2)):
                ref[key] = s.ask(key + " reference", conversation(seed, turns), a.tokens)
            ref_c = chain(s, a.tokens)
        finally:
            s.stop()
    finally:
        files = sorted(os.listdir(states)) if os.path.isdir(states) else []
        shutil.rmtree(tmp, ignore_errors=True)
    ok = True
    for key in ("A1", "B1", "A2", "A3", "B2"):
        same = got[key]["text"] == ref[key]["text"]
        print(f"{key}: text {'identical' if same else 'different (another split)'}"
              + ("" if same else f"\n   with states: {got[key]['text']!r}\n   reference:   {ref[key]['text']!r}"))
    # back to A, A after a restart and B after a restart resume inside their own conversation
    for key in ("A2", "A3", "B2"):
        opening = got["A1"]["prompt_n"] * 0.8
        fine = got[key]["cached"] > opening
        ok &= fine
        print(f"{key}: reused {got[key]['cached']} of {got[key]['prompt_n']} prompt tokens "
              f"(reference server reused {ref[key]['cached']}) {'ok' if fine else 'TOO FEW'}")
    # the reply of turn 2 was read while idle: turn 3 starts after it, and says the same
    for i in range(3):
        same = got_c[i]["text"] == ref_c[i]["text"]
        print(f"C{i + 1}: text {'identical' if same else 'different (another split)'}; reused {got_c[i]['cached']} of {got_c[i]['prompt_n']} "
              f"(reference {ref_c[i]['cached']})")
    fine = ahead["used"] >= 1 and got_c[2]["cached"] > ref_c[2]["cached"]
    ok &= fine
    print("read ahead:", ahead, "ok" if fine else "NOT USED")
    print("disk states after server 1:", d1, "after server 2:", d2, "files:", len(files))
    print("state_disk:", "ok" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
