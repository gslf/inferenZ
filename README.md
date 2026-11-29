# inferenZ

**A single-model inference engine in C for Qwen3.8-Flash-Next (125B parameters, 6B active), with SSD expert streaming on Linux and native Windows.** On NVIDIA systems it can split work across the CPU and GPU, keeping frequently used experts and dense projections in VRAM.

Qwen3.8-Flash-Next is a hybrid model:
- 48 layers: 36 Gated DeltaNet (linear attention with a recurrent state) and 12 sparse QSA attention layers;
- 4-stream hyper-connections instead of a single residual;
- a 512-expert MoE in every layer (top-10);
- a 51 GB hashed n-gram embedding;
- an MTP layer for speculative decoding.

On the reference laptop (Core Ultra 7 265U, 62 GB of RAM) it decodes 9.8 tokens/s, 12.0 with MTP speculative decoding (`inz bench --tokens 160`, warm expert cache, greedy).


## Quick start

Use an x86-64 CPU with AVX2, FMA and F16C. AVX-VNNI accelerates supported kernels when available. Allow about 64 GB of RAM for the reference configuration. Place the converted model at `models/qwen3.8-flash-next-q4q8.inz.gguf` or pass `-m PATH`. [Get the model and convert it](#get-the-model-and-convert-it).

### Windows 10 and 11

Use a 64-bit LLVM-MinGW toolchain with Clang 21, OpenMP and winpthreads, CMake 3.21 or later, and MinGW Make. Put the toolchain's `bin` directory on `PATH` for both the build and the runtime DLLs. To build CUDA support, install the NVIDIA CUDA Toolkit and its supported Visual Studio x64 C++ build tools before configuring. CMake detects `nvcc` and the host compiler.

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_C_COMPILER=clang
cmake --build build --parallel
ctest --test-dir build --output-on-failure
.\build\inz.exe serve
```

Windows uses overlapped SSD reads with I/O completion ports for expert streaming. Warm-start scores and prompt snapshots live under `%LOCALAPPDATA%\inferenz`.

### Linux

Install GCC 15 or later (or Clang 19 with `make CC=clang-19`), liburing and OpenMP. The default build detects `nvcc` on `PATH`.

```sh
make
./inz serve
```

### Automatic CUDA selection

Keep `inz_cuda.dll` or `libinz_cuda.so` beside the executable. The runtime detects a compatible NVIDIA driver and GPU (compute capability 7.5 or newer). The default Q4Q8 model can use CUDA for these operations.

- The input and output projections in DeltaNet and sparse attention use GPU-resident Q8G weights. Related input projections share a transfer. Larger prompt batches use INT8 Tensor Cores. Recurrent state, sparse attention scoring and the KV cache stay on the CPU.
- Routed Q4L experts run both projections and the intermediate activation on the GPU when their weights are resident. The CPU computes the remaining experts while the GPU works. At startup, the cache targets all free VRAM reported by CUDA after the other inference allocations. Warm-start scores seed the VRAM cache, and repeated routes can displace colder entries. With free VRAM slots, prompt processing also admits experts by frequency within each layer. Its per-layer transfer budget leaves room for the generated continuation. When the warm set exceeds the RAM budget, the engine uses both tiers to retain more distinct experts. A prompt batch assigning 12 or more tokens to the same expert uses the existing CPU GEMM for that expert.
- The shared Q8G expert and the four-stream hyper-connection mixers can also run on the GPU for short batches. The runtime checks the output head against the CPU and measures the full projection, including transfers. It separately times the exact F16 candidate rows when the two-stage head is active.

With automatic placement, the engine times complete draft and verification steps. After two warm-up steps it compares CPU and hybrid execution for eight steps, extending to sixteen when the difference is small. The decision is specific to the draft count. If the CPU wins while the GPU cache is cold, the engine repeats calibration once more than 512 additional experts are resident. The server exposes the selected placement and actual dispatch counts at `/v1/diag`. Missing CUDA support falls back to CPU inference.

Set `INZ_CUDA=0` to force CPU inference (PowerShell: `$env:INZ_CUDA="0"`). Clear it with `Remove-Item Env:INZ_CUDA` to restore automatic selection. For a CPU-only executable configure CMake with `-DINZ_CUDA=OFF`. On Linux `make CUDA=0` skips building the optional module.

### Using the server

Open <http://127.0.0.1:8080> once the server prints `serving on http://127.0.0.1:8080`.

- **Start-up** takes about a minute: the dense weights load, then the expert cache is warmed with the experts used in earlier sessions (on Linux, `~/.cache/inferenz/`).
- **The first answers are slower** while the cache adapts to what you ask.
- **Stop** with `Ctrl+C`. The server saves which experts were used, so the next start is faster.

### The web UI

- **Thinking** sets the reasoning effort. At *high* the model may think for minutes before it answers; *medium* or *low* suit quick questions, *off* answers directly.
- **Monitor** shows live speed, expert-cache hit rate, MTP acceptance and where each token's time goes.

### The terminal

```sh
./inz run --effort medium
```

Type a message and press Enter; `/quit` exits.

### Other programs

The same server is an OpenAI-compatible API at `http://127.0.0.1:8080/v1` (any API key works unless `--api-key` is set). It supports tool calls, so an agent harness can give the model its own tools (running code, reading files, etc.).

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Ciao!"}],"reasoning_effort":"medium"}'
```

### Memory

The engine sizes its expert cache automatically and leaves max(10 GB, 30% of RAM) to the rest of the system. If the minimum cache does not fit, startup stops with a clear error. On the 62 GB reference laptop that gives the cache about 35 GiB (57% of the experts) and the whole engine about 42 GB.

- **`Killed` at start-up, or a sluggish desktop**, means the system ran short of memory: close other large programs, or give the engine less with `--cache 30G` or a larger `--ram-reserve`.
- **On a machine doing nothing else**, `--ram-reserve 8` leaves more room to the cache, which is faster.



## References

- **Recent improvements.** [Speed and reliability](docs/ANALISI-2026-10-25.md). Decoding is 9-12% faster since the kernels prefetch the next rows and the matrices that share an input run as one dispatch ([QUANTIZATION.md](docs/QUANTIZATION.md#why-decoding-is-cheap), [ARCHITECTURE.md](docs/ARCHITECTURE.md#threading)).

- **Architecture overview.** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- **Diagnostics.** [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md)
- **OpenAI-compatible API**: chat (reasoning, tools, streaming), completions. [docs/API.md](docs/API.md)
- **The model.** [How it works](docs/MODEL.md). Quantized weights and the fast output screen are approximations; validation compares their predictions with the reference model.
- **Precision and speed.** [Weight formats and calibration](docs/QUANTIZATION.md).
- **SSD expert streaming.** One 4 KiB-aligned blob per expert, Linux `io_uring` + `O_DIRECT` or Windows I/O completion ports, an LRFU cache, router lookahead prefetch, and missing experts computed in arrival order. [docs/STREAMING.md](docs/STREAMING.md)
- **MTP speculative decoding** with exact speculative sampling. The 113 MB recurrent state is snapshotted during verification, so a rejected draft costs a copy. [docs/SPECULATIVE.md](docs/SPECULATIVE.md)



## Get the model and convert it

`tools/hfget.py` downloads the official FP8 checkpoint in priority order: dense weights first, then the n-gram table, then the experts layer by layer. It resumes after interruptions. The converter can start while the download is still running.

```sh
mkdir -p models && chattr +C models          # btrfs: no CoW/compression, so O_DIRECT works
python3 -I tools/hfget.py Qwen/Qwen3.8-Flash-Next-FP8 models/Qwen3.8-Flash-Next-FP8 --skip-vision

# 1. the exact recipe (also the reference for the others)
./inz convert --src models/Qwen3.8-Flash-Next-FP8 --out models/qwen3.8-flash-next-q8.inz.gguf --head F16 --embed F16

# 2. importance matrix: input statistics of every matrix on a calibration text (token ids, comma-separated)
INZ_IMATRIX=qwen38.imx ./inz dump -m models/qwen3.8-flash-next-q8.inz.gguf --exact-head --tokens @calib.txt --last 1 --out /dev/null

# 3. the recommended recipe
./inz convert --src models/Qwen3.8-Flash-Next-FP8 --out models/qwen3.8-flash-next-q4q8.inz.gguf --imatrix qwen38.imx --experts Q4L --dense Q8G --hc Q8G --shared Q8G --ple Q8G --router F16 --head F16 --screen Q4L --embed F16
```



## License

The code is under the MIT license ([LICENSE](LICENSE)).

- `src/unicode_tables.inc` is generated from the Unicode Character Database (© Unicode, Inc., Unicode License v3).
- The model weights are not part of this repository and are under their own license (see the model card).
