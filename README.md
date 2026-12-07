# Distributed Matrix Multiplication using MPI (`mpi4py`)

A Python implementation of **distributed matrix multiplication** using **Message Passing Interface (MPI)** (`mpi4py`). This project compares the total execution time of multiplying two $N \times N$ matrices on a **single system** versus splitting the workload equally across **two MPI processes** and merging the partial results.

> **Course:** Distributed Systems (`CSE1817OE31`)  
> **Institution:** Department of Computer Science and Engineering, Jorhat Engineering College

---

## What This Project Does

1. **Generates** two $N \times N$ matrices, $A$ and $B$ (defaults to **$20 \times 20$**).
2. **Single-System Run:** Multiplies $A \times B$ entirely on Process 0 and records the baseline time.
3. **Distributed Run (2 Processes):**
   * Splits Matrix $A$ row-wise into two equal halves (for $20 \times 20$: **10 rows** each).
   * **Process 0** sends the second half of $A$ along with full Matrix $B$ to **Process 1** via `comm.send()`.
   * Both processes compute their respective halves in parallel.
   * **Process 1** sends its partial result back to **Process 0**, which merges both halves into the final $N \times N$ matrix.
4. **Verification & Timing:** Checks that the merged distributed matrix matches the single-system result exactly (`True`) and prints the time comparison (including communication and merge overhead).

| Process | Role | Work Assigned (for $20 \times 20$) |
| :--- | :--- | :--- |
| **Rank 0** | Coordinator & Worker | Rows `0–9` of $A \times B$, sends/receives data, merges results, measures time |
| **Rank 1** | Worker | Rows `10–19` of $A \times B$, returns partial matrix to Rank 0 |

---

## Project Structure

```text
distributed-matrix-multiplication/
├── distributed_matrix.py   # Main script (single-system vs. 2-process MPI multiplication)
└── README.md               # Project documentation and usage guide
```

---

## Prerequisites

* **OS:** Ubuntu 22.04 (or any Linux distribution with OpenMPI)
* **Python:** Python 3.8+
* **Libraries:** `openmpi-bin` and `python3-mpi4py`

Install the required packages on Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y git openmpi-bin python3-mpi4py
```

---

## Quick Start (How to Run)

### 1. Run with Default Matrix Size (`20 x 20`)

```bash
mpirun -np 2 python3 distributed_matrix.py
```

### 2. Run with a Larger Matrix Size (Optional)

Pass any even integer as an argument (for example, `250` for a $250 \times 250$ matrix):

```bash
mpirun -np 2 python3 distributed_matrix.py 250
```

---

## Sample Output

Running the default `20 x 20` comparison produces output similar to this:

```text
=== Matrix Multiplication Comparison (20 x 20) ===
Work split              : 10 rows on Process 0 (ubuntu-pc) + 10 rows on Process 1
Single-system time      : 0.7214 ms
Distributed + merge time: 1.8540 ms
Results match exactly   : True

Sample output (top-left 3x3 of merged result):
  [412, 489, 510]
  [465, 503, 528]
  [430, 471, 495]
```

---

## Troubleshooting

| Issue | Fix |
| :--- | :--- |
| **`There are not enough slots available`** | Add the `--oversubscribe` flag: `mpirun --oversubscribe -np 2 python3 distributed_matrix.py` |
| **`ModuleNotFoundError: No module named 'mpi4py'`** | Install the system package via `sudo apt install -y python3-mpi4py` |
| **`Error: Run this script with exactly 2 processes`** | Ensure you launch with `mpirun -np 2` instead of plain `python3` |