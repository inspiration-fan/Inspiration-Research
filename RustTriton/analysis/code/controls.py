"""Two external controls. Run on one idle H20 with OMP_NUM_THREADS=1."""

import sys, csv, math, statistics, time
from functools import lru_cache
import numpy as np
import torch, triton
import triton.language as tl

torch.set_float32_matmul_precision("highest")
torch._dynamo.config.recompile_limit = 128
torch._dynamo.config.accumulated_recompile_limit = 1024


@triton.jit
def activate(A, B, C, n: tl.constexpr, q: tl.constexpr):
    idx = 256 * tl.program_id(0) + tl.arange(0, 256)
    x = tl.load(A + idx, idx < n, 0.0)
    b = tl.load(B + idx, idx < n, 0.0)
    if q == 0:
        y = tl.maximum(x, 0.0) * b
    elif q == 1:
        y = x / (1.0 + tl.exp(-x)) * b
    else:
        y = x / (1.0 + tl.exp(-1.59576912 * (x + 0.044715 * x * x * x))) * b
    tl.store(C + idx, y, idx < n)


def block(x, a, b, d, q, f):
    u = x @ a
    z = (x @ b) if f else b
    if q == 0:
        h = torch.relu(u) * z
    elif q == 1:
        h = torch.nn.functional.silu(u) * z
    else:
        h = torch.nn.functional.gelu(u, approximate="tanh") * z
    return h if f else h @ d


@lru_cache(None)
def pool(seed):
    x = seed
    values = np.empty(1500000, dtype=np.float32)
    for i in range(len(values)):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        values[i] = (((x >> 8) % 15) - 7) / 32.0
    return values


def sample(m, k, h, p, q, f, r):
    off = 0

    def make(a, b):
        nonlocal off
        data = pool((17, 903)[r])[off : off + a * b].reshape(a, b)
        off += a * b
        return torch.from_numpy(data)

    x, a, b = make(m, k), make(k, h), make(k if f else m, h)
    d = a if f else make(h, p)
    args = (x, a, b, d)
    ref = block(*(t.double() for t in args), q, f)
    return [t.cuda() for t in args], ref


def capture(fn):
    y = fn()
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(8):
            y = fn()
    for _ in range(5):
        graph.replay()
    stream.synchronize()
    return y, graph


def measure(g):
    start.record(stream)
    g.replay()
    stop.record(stream)
    stop.synchronize()
    value = round(start.elapsed_time(stop) * 1e6)
    assert value > 0
    return value


def check(y, ref):
    error = (y.cpu().double() - ref).abs()
    assert (error <= 2.0e-4 + 2.0e-4 * ref.abs()).all(), (error.max(), ref.abs().max())
    return error.max().item()


CONFIGS = [
    (16, 16, 64, 1, 3),
    (32, 32, 64, 4, 3),
    (32, 32, 16, 2, 2),
    (64, 32, 32, 4, 3),
    (32, 64, 32, 4, 3),
    (64, 64, 32, 4, 3),
]


def make_kernel(benchmark):
    global tl
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config(dict(BM=m, BN=n, BK=k), num_warps=w, num_stages=s)
            for m, n, k, w, s in CONFIGS
        ],
        key=["M", "N", "K"],
        do_bench=benchmark,
        cache_results=False,
    )
    @triton.jit
    def gemm(
        A,
        B,
        C,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols: tl.constexpr = (N + BN - 1) // BN
        group = pid // (8 * cols)
        first = group * 8
        height = tl.minimum(tl.cdiv(M, BM) - first, 8)
        local = pid % (8 * cols)
        row = (first + local % height) * BM + tl.arange(0, BM)
        col = (local // height) * BN + tl.arange(0, BN)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        for i in range(0, tl.cdiv(K, BK)):
            d = i * BK + tl.arange(0, BK)
            a = tl.load(
                A + row[:, None] * K + d[None, :],
                (row[:, None] < M) & (d[None, :] < K),
                0.0,
            )
            b = tl.load(
                B + d[:, None] * N + col[None, :],
                (d[:, None] < K) & (col[None, :] < N),
                0.0,
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(
            C + row[:, None] * N + col[None, :],
            acc,
            (row[:, None] < M) & (col[None, :] < N),
        )

    return gemm


def run(m, k, h, p, q, f, r):
    (x, a, b, d), ref = sample(m, k, h, p, q, f, r)
    u = torch.empty((m, h), device="cuda")
    z = torch.empty_like(u) if f else b
    w = torch.empty_like(u)
    out = torch.empty((m, p), device="cuda")
    timings = []

    def bench(call, quantiles):
        _, cg = capture(call)
        t = sorted(measure(cg) for _ in range(15))
        timings.append(t)
        return [t[round(frac * 14)] / 8e6 for frac in quantiles]

    mm = make_kernel(bench)
    mm.cache_results = False
    configs = []

    def mul(X, Y, Z, M, N, K):
        def grid(meta):
            return (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)

        code = mm[grid](X, Y, Z, M, N, K)
        assert "tf32" not in code.asm["ptx"].lower()
        if len(configs) < 2:
            configs.append(mm.configs.index(mm.best_config))

    def manual():
        mul(x, a, u, m, h, k)
        if f:
            mul(x, b, z, m, h, k)
        activate[(triton.cdiv(m * h, 256),)](
            u, z, w, m * h, q, num_warps=4, num_stages=1
        )
        if f:
            return w
        mul(w, d, out, m, p, h)
        return out

    def ind():
        return compiled(x, a, b, d, q, f)

    records = []
    for method, fn in [("triton", manual), ("inductor", ind)]:
        stream.synchronize()
        start_ns = time.perf_counter_ns()
        y = fn()
        stream.synchronize()
        cold = (time.perf_counter_ns() - start_ns) // 1000
        check(y, ref)
        if method == "triton":
            assert len(timings) == (6 if f else 12), len(timings)
        y, cg = capture(fn)
        y.fill_(float("nan"))
        cg.replay()
        err = check(y, ref)
        records.append((cg, method, cold, err))
    logs = [[], []]
    for t in range(36):
        for i in (0, 1) if (t + r) % 2 == 0 else (1, 0):
            logs[i].append(measure(records[i][0]))
    for i, (_, method, cold, err) in enumerate(records):
        py = method == "triton"
        print(
            r,
            m,
            k,
            h,
            p,
            int(f),
            q,
            method,
            cold,
            err,
            len(timings) if py else -1,
            ":".join(map(str, configs)) if py else "-",
            " ".join(map(str, logs[i])),
            sep=",",
            flush=True,
        )


if __name__ == "__main__":
    stream = torch.cuda.Stream()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    compiled = torch.compile(block, backend="inductor", fullgraph=True, dynamic=False)
    hold = "--holdout" in sys.argv
    sizes = (
        [(256, 1024, 256), (1024, 256, 1024), (192, 768, 384), (511, 257, 513)]
        if hold
        else [(128, 512, 128), (512, 128, 512), (320, 640, 320), (255, 513, 257)]
    )
    rows = [
        (m, k, h, h if f else p, q, f)
        for m in ((32, 128, 384) if hold else (16, 96, 257))
        for k, h, p in sizes
        for f in (False, True)
        for q in range(3)
    ]
    print(
        "pass,m,k,h,p,fork,gate,method,first_us,max_error,attempts,configs,samples_ns",
        flush=True,
    )
    with torch.cuda.stream(stream), torch.no_grad():
        for r in (0, 1):
            for case in rows[::-1] if r else rows:
                run(*case, r)
