"""Experiment 7: Profiling and GPU Utilization.

Baseline: pageable host memory, default stream, blocking copies.
Optimized: pinned host memory, two CUDA streams, double buffering.
"""
import argparse
import math
import time

import torch


def make_weights(n: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return (torch.randn(n, n, generator=generator) / math.sqrt(n)).cuda()


def make_host_batches(rows: int, cols: int, pinned: bool, unique: int = 4):
    """Create a small set of host batches and reuse them to limit host RAM."""
    generator = torch.Generator().manual_seed(0)
    batches = []
    for _ in range(unique):
        batch = torch.randn(rows, cols, generator=generator)
        batches.append(batch.pin_memory() if pinned else batch)
    return batches


def compute(x: torch.Tensor, w: torch.Tensor, reps: int) -> torch.Tensor:
    """GPU work for one batch: GEMM, element-wise operations, and reduction."""
    y = x
    for _ in range(reps):
        y = y @ w
        y = torch.relu(y)
        y = y.mul_(0.5).add_(1.0)
    return y.sum(dim=1)


def run_baseline(host, w, reps: int, nbatches: int) -> torch.Tensor:
    results = []
    for i in range(nbatches):
        x = host[i % len(host)].cuda()  # blocking copy from pageable host memory
        result = compute(x, w, reps)
        results.append(result.cpu())   # blocking device-to-host copy
    torch.cuda.synchronize()
    return torch.stack(results)


def run_optimized(host, w, reps: int, nbatches: int) -> torch.Tensor:
    rows, cols = host[0].shape
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()

    # Two device buffers allow one batch to be processed while the next is copied.
    buffers = [torch.empty(rows, cols, device="cuda") for _ in range(2)]
    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]
    output_host = torch.empty(nbatches, rows, pin_memory=True)

    torch.cuda.synchronize()
    for event in freed:
        event.record(compute_stream)  # both buffers are initially free

    def issue_copy(batch_index: int) -> None:
        slot = batch_index % 2
        copy_stream.wait_event(freed[slot])  # do not overwrite a buffer still in use
        with torch.cuda.stream(copy_stream):
            buffers[slot].copy_(
                host[batch_index % len(host)], non_blocking=True
            )
            copied[slot].record(copy_stream)

    issue_copy(0)
    for i in range(nbatches):
        slot = i % 2
        if i + 1 < nbatches:
            issue_copy(i + 1)  # prefetch the next batch

        compute_stream.wait_event(copied[slot])  # wait only for this batch's copy
        with torch.cuda.stream(compute_stream):
            result = compute(buffers[slot], w, reps)
            freed[slot].record(compute_stream)  # safe to reuse after compute finishes
            output_host[i].copy_(result, non_blocking=True)

    torch.cuda.synchronize()
    return output_host


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 7 CUDA workload profiler")
    parser.add_argument("--mode", choices=["baseline", "optimized"], required=True)
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-batches", type=int, default=10)
    args = parser.parse_args()

    if args.batches < 1 or args.profile_batches < 1 or args.reps < 1:
        raise SystemExit("batches, profile-batches, and reps must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available - check the driver and CUDA PyTorch build.")

    use_pinned_memory = args.mode == "optimized"
    run_fn = run_optimized if use_pinned_memory else run_baseline
    host = make_host_batches(args.rows, args.cols, use_pinned_memory)
    weights = make_weights(args.cols)

    print(f"GPU        : {torch.cuda.get_device_name(0)}")
    print(f"PyTorch    : {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"Mode       : {args.mode}")
    print(f"Batch size : {args.rows * args.cols * 4 / 1e6:.1f} MB")
    print(f"Batches    : {args.batches}")

    # Warm-up for CUDA initialization, cuBLAS, and allocator setup.
    run_fn(host, weights, args.reps, 3)
    torch.cuda.synchronize()

    start = time.perf_counter()
    results = run_fn(host, weights, args.reps, args.batches)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print(f"Total time : {elapsed:.3f} s")
    print(f"Per batch  : {elapsed / args.batches * 1000:.2f} ms")
    print(f"Throughput : {args.batches / elapsed:.1f} batches/s")
    print(f"Checksum   : {results.double().sum().item():.6e}")

    if args.profile:
        from torch.profiler import profile, ProfilerActivity

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            run_fn(host, weights, args.reps, args.profile_batches)
            torch.cuda.synchronize()
        trace_name = f"trace_{args.mode}.json"
        profiler.export_chrome_trace(trace_name)
        print(f"\nTrace saved: {trace_name}")
        try:
            print(profiler.key_averages().table(sort_by="cuda_time_total", row_limit=10))
        except Exception:
            print(profiler.key_averages().table(row_limit=10))


if __name__ == "__main__":
    main()
