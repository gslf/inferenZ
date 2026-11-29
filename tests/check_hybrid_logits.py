"""Compare complete CPU and CUDA logit rows on the converted Qwen model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


TOKENS = (248045, 872, 198, 785, 1243, 374, 264, 220, 847, 1849, 11, 320, 1083, 696,
          878, 294, 288, 303, 1088, 481, 466, 609, 1139, 277, 1729, 331, 794, 287,
          13, 248046, 198)
ROWS, VOCAB = 12, 248320


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cpu-binary", type=Path, help="independent CPU build for the reference")
    parser.add_argument("--model", type=Path, default=Path("models/qwen3.8-flash-next-q4q8.inz.gguf"))
    parser.add_argument("--cache", default="24G")
    parser.add_argument("--exact-head", action="store_true")
    parser.add_argument("--cold-experts", action="store_true", help="exercise admission from an empty device cache")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="inz-logits-") as temp:
        output = Path(temp) / "rows.f32"
        for stepwise in (False, True):
            scores = Path(temp) / f"{int(stepwise)}.scores"
            flags = ["--stepwise"] if stepwise else []
            if args.exact_head:
                flags.append("--exact-head")
            for mode in ("cpu", "auto"):
                binary = (args.cpu_binary or args.binary) if mode == "cpu" else args.binary
                # The CPU run records the hotlist so the GPU run exercises resident experts.
                if mode == "auto" and args.cold_experts:
                    scores.unlink(missing_ok=True)
                cmd = [str(binary.resolve()), "dump", "-v", "-m", str(args.model), "--tokens",
                       ",".join(map(str, TOKENS)), "--last", str(ROWS), "-c", "256", "--cache",
                       args.cache, "--hotlist", str(scores), "--state-dir", "off", "--out", str(output), *flags]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      env=dict(os.environ, INZ_CUDA="0" if mode == "cpu" else "auto"))
                if proc.returncode:
                    raise RuntimeError(proc.stderr.decode(errors="replace"))
                values = output.read_bytes()
                if len(values) != ROWS * VOCAB * 4:
                    raise ValueError(f"Unexpected logit dump size {len(values)}")
                if mode == "cpu":
                    reference = values
                    continue
                diag = next(json.loads(line) for line in proc.stderr.splitlines() if line.startswith(b'{"state"'))
                if not (diag["cuda_attention_calls"] and diag["cuda_expert_routes"]):
                    raise RuntimeError("This check requires GPU attention and routed experts")
                if values != reference:
                    first = next(i for i, (a, b) in enumerate(zip(values, reference)) if a != b) // 4
                    raise AssertionError(f"Logits differ at row {first // VOCAB}, token ID {first % VOCAB}")
                kind = "stepwise" if stepwise else "batched"
                print(f"{kind}: {ROWS * VOCAB:,} matching logits, SHA-256 {hashlib.sha256(values).hexdigest()}",
                      flush=True)


if __name__ == "__main__":
    main()
