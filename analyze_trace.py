"""Analyze PyTorch Chrome traces for GPU busy time, copies, overlap, and gaps."""
import collections
import json
import sys

GAP_US = 50
COMPUTE_HINTS = ("gemm", "sgemm", "cutlass", "cublas", "conv", "wmma")


def merge(intervals):
    intervals = sorted(intervals)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def total(intervals):
    return sum(end - start for start, end in intervals)


def overlap(first, second):
    i = j = amount = 0
    while i < len(first) and j < len(second):
        start = max(first[i][0], second[j][0])
        end = min(first[i][1], second[j][1])
        if end > start:
            amount += end - start
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return amount


def label_kernel(name):
    lower_name = name.lower()
    return "compute-bound" if any(hint in lower_name for hint in COMPUTE_HINTS) else "memory-bound"


def analyze(path):
    with open(path, encoding="utf-8") as trace_file:
        data = json.load(trace_file)
    events = data["traceEvents"] if isinstance(data, dict) else data

    kernels = []
    copies = []
    kernel_names = collections.defaultdict(lambda: [0, 0.0])
    copy_names = collections.defaultdict(lambda: [0, 0.0])

    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat", "")
        start = event.get("ts", 0)
        duration = event.get("dur", 0)
        name = event.get("name", "unknown")[:60]
        if category == "kernel":
            kernels.append([start, start + duration])
            kernel_names[name][0] += 1
            kernel_names[name][1] += duration
        elif category in ("gpu_memcpy", "gpu_memset"):
            copies.append([start, start + duration])
            copy_names[name][0] += 1
            copy_names[name][1] += duration

    if not kernels:
        print(f"{path}: no GPU kernels found in trace")
        return None

    merged_kernels = merge(kernels)
    merged_copies = merge(copies)
    start_time = min(merged_kernels[0][0], merged_copies[0][0] if merged_copies else merged_kernels[0][0])
    end_time = max(merged_kernels[-1][1], merged_copies[-1][1] if merged_copies else merged_kernels[-1][1])
    span = end_time - start_time
    busy = total(merged_kernels)
    gaps = [merged_kernels[i + 1][0] - merged_kernels[i][1] for i in range(len(merged_kernels) - 1)]
    large_gaps = [gap for gap in gaps if gap > GAP_US]

    print("=" * 72)
    print(path)
    print("=" * 72)
    print(f"Profiled window            : {span / 1000:9.2f} ms")
    print(f"Kernel busy time           : {busy / 1000:9.2f} ms")
    print(f"GPU utilization (busy/span): {100 * busy / span:9.1f} %")
    print(f"Copy (memcpy) busy time    : {total(merged_copies) / 1000:9.2f} ms")
    print(f"Copy overlapped with kernel: {overlap(merged_kernels, merged_copies) / 1000:9.2f} ms")
    print(f"Idle gaps > {GAP_US} us        : {len(large_gaps):9d}   (total {sum(large_gaps) / 1000:.2f} ms)")

    print("\nKernels (GEMM/cuBLAS name hint = compute-bound; others = memory-bound)")
    print(f"{'calls':>6} {'total ms':>10}  {'label':<14} name")
    for name, (count, duration) in sorted(kernel_names.items(), key=lambda item: -item[1][1]):
        print(f"{count:6d} {duration / 1000:10.2f}  {label_kernel(name):<14} {name}")

    print("\nMemory copies")
    print(f"{'calls':>6} {'total ms':>10}  name")
    for name, (count, duration) in sorted(copy_names.items(), key=lambda item: -item[1][1]):
        print(f"{count:6d} {duration / 1000:10.2f}  {name}")
    print()
    return span, busy, total(merged_copies), overlap(merged_kernels, merged_copies), len(large_gaps)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python analyze_trace.py trace_*.json")
    rows = []
    for path in sys.argv[1:]:
        result = analyze(path)
        if result:
            rows.append((path, result))
    if len(rows) > 1:
        print("SUMMARY")
        print(f"{'file':<24}{'window ms':>10}{'util %':>8}{'overlap ms':>12}{'gaps':>6}")
        for path, (span, busy, _copy_time, overlap_time, gap_count) in rows:
            print(f"{path:<24}{span / 1000:10.1f}{100 * busy / span:8.1f}{overlap_time / 1000:12.1f}{gap_count:6d}")


if __name__ == "__main__":
    main()
