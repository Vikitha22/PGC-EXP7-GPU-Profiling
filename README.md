# Experiment 7: GPU Profiling and Utilization Analysis

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-76B900?logo=nvidia)
![Nsight Systems](https://img.shields.io/badge/Profiler-NVIDIA%20Nsight%20Systems-76B900)

## 1. Overview

This experiment focuses on profiling GPU workloads and analyzing GPU utilization using Python, PyTorch, CUDA, and NVIDIA Nsight Systems.

Two execution approaches are implemented and compared:

- **Baseline:** Standard GPU workload execution.
- **Optimized:** GPU workload execution with optimized memory-transfer handling.

The objective is to understand GPU execution behavior, identify performance bottlenecks, analyze memory transfers and kernel activity, and compare execution performance.

## 2. Objectives

- Execute a computational workload using the GPU.
- Profile GPU activity using NVIDIA Nsight Systems.
- Analyze CUDA kernel execution and memory transfers.
- Compare baseline and optimized execution.
- Study the effect of memory-transfer optimization on performance.
- Visualize GPU activity using profiling timelines.

## 3. Hardware and Software Requirements

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 |
| CUDA Runtime | 12.8 |
| NVIDIA Driver | 610.88 |
| Profiler | NVIDIA Nsight Systems 2026.6.1 |
| Operating System | Windows 11 |

## 4. Project Structure

```text
PGC-EXP7-GPU-Profiling/
│
├── gpu_workload.py
├── analyze_trace.py
├── results.txt
├── profiling_statistics.txt
│
├── trace_baseline.json
├── trace_optimized.json
│
├── nsys_baseline.nsys-rep
├── nsys_optimized.nsys-rep
├── nsys_baseline.sqlite
├── nsys_optimized.sqlite
│
├── screenshots/
│   ├── 01_gpu_info.png
│   ├── 02_baseline_output.png
│   ├── 03_optimized_output.png
│   ├── 04_nsys_baseline.png
│   └── 05_nsys_optimized.png
│
└── README.md
```

## 5. Implementation

### Baseline Execution

The baseline implementation executes the GPU workload using the standard memory-transfer and execution approach.

It provides a reference for measuring execution time and analyzing GPU activity.

### Optimized Execution

The optimized implementation uses improved memory-transfer handling to reduce data-transfer overhead.

The Nsight Systems profiling statistics show the use of pinned host memory, CUDA streams, and CUDA events in the optimized execution.

These techniques help improve the efficiency of transferring data between CPU and GPU.

## 6. Execution Procedure

### Step 1: Install Dependencies

```bash
pip install torch
```

### Step 2: Verify GPU Availability

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Step 3: Run Baseline Workload

```bash
python gpu_workload.py --mode baseline
```

### Step 4: Run Optimized Workload

```bash
python gpu_workload.py --mode optimized
```

### Step 5: Profile Baseline Execution

```bash
nsys profile --trace=cuda --output=nsys_baseline python gpu_workload.py --mode baseline
```

### Step 6: Profile Optimized Execution

```bash
nsys profile --trace=cuda --output=nsys_optimized python gpu_workload.py --mode optimized
```

The generated `.nsys-rep` reports can be opened using NVIDIA Nsight Systems.

## 7. Performance Results

The following measurements were obtained from unprofiled execution runs.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total Execution Time | 3.876 s | 1.933 s |
| Average Time per Batch | 19.38 ms | 9.67 ms |
| Throughput | 51.6 batches/s | 103.4 batches/s |
| Checksum | 4.198830e+09 | 4.198830e+09 |

### Performance Improvement

- **Speedup:** 2.01x
- **Execution Time Reduction:** 50.1%
- **Throughput:** Increased from 51.6 to 103.4 batches per second.
- **Correctness:** Both executions produced the same checksum.

The optimized execution completed in approximately half the baseline execution time while maintaining the same computational result.

## 8. GPU Profiling Analysis

NVIDIA Nsight Systems was used to examine CUDA kernel execution, memory operations, and CUDA API activity.

### Baseline Profiling

The baseline profiling statistics showed:

- 204 Host-to-Device memory transfers.
- Approximately 2.016 seconds of total Host-to-Device transfer time.
- Multiple CUDA kernel launches.
- Significant time spent transferring data from host memory to device memory.

### Optimized Profiling

The optimized profiling statistics showed:

- 204 Host-to-Device memory transfers.
- Approximately 1.007 seconds of total Host-to-Device transfer time.
- Use of pinned host memory.
- CUDA streams and events for managing asynchronous operations.

### Memory Transfer Comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| Host-to-Device Operations | 204 | 204 |
| Total Transfer Time | 2.016 s | 1.007 s |
| Transfer Time Reduction | — | 50.1% |

The optimized approach reduced Host-to-Device transfer time by approximately 50.1%.

The GPU kernel execution times remained broadly similar. Therefore, the improvement in overall performance is primarily associated with reduced memory-transfer overhead rather than faster individual computational kernels.

## 9. Screenshots and Visual Results

### 9.1 GPU Configuration

![GPU Information](screenshots/01_gpu_info.png)

### 9.2 Baseline Execution

![Baseline Execution](screenshots/02_baseline_output.png)

### 9.3 Optimized Execution

![Optimized Execution](screenshots/03_optimized_output.png)

### 9.4 Baseline GPU Profiling

![Baseline Nsight Systems Timeline](screenshots/04_nsys_baseline.png)

### 9.5 Optimized GPU Profiling

![Optimized Nsight Systems Timeline](screenshots/05_nsys_optimized.png)

## 10. Key Observations

1. GPU profiling helps identify performance bottlenecks in an application.
2. Memory-transfer overhead can significantly affect overall execution time.
3. Pinned host memory can improve Host-to-Device transfer performance.
4. CUDA streams and events help manage asynchronous GPU operations.
5. Profiling provides detailed information about kernel execution, memory operations, and CUDA API activity.
6. The optimized implementation achieved approximately 2.01x overall speedup in the measured runs.

## 11. Conclusion

This experiment demonstrated how GPU profiling can be used to understand and improve application performance.

The baseline and optimized implementations were compared using execution-time measurements and NVIDIA Nsight Systems profiling.

The optimized implementation achieved a 2.01x speedup and reduced overall execution time by approximately 50.1%.

The profiling analysis also showed a significant reduction in Host-to-Device memory-transfer time.

Thus, the experiment highlights the importance of memory-transfer optimization and GPU profiling in developing efficient GPU applications.

## 12. Tools Used

- Python
- PyTorch
- CUDA
- NVIDIA GeForce RTX 5060 Ti
- NVIDIA Nsight Systems
- Perfetto Trace Viewer
- Git and GitHub
