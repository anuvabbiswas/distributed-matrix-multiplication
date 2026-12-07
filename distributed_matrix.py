import random
import sys
import time
from mpi4py import MPI


def multiply_matrices(A_part, B):
    """Multiply a block of rows from A (rows_a x cols_a) with full matrix B (cols_a x cols_b)."""
    rows_a = len(A_part)
    cols_a = len(A_part[0])
    cols_b = len(B[0])

    result = [[0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for k in range(cols_a):
            a_ik = A_part[i][k]
            for j in range(cols_b):
                result[i][j] += a_ik * B[k][j]
    return result


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    host = MPI.Get_processor_name()

    # Default to 20x20 as requested by the professor; allow optional CLI override
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20

    if size != 2:
        if rank == 0:
            print("Error: Run this script with exactly 2 processes.")
            print("Usage: mpirun -np 2 python3 distributed_matrix.py [matrix_size]")
        sys.exit(1)

    A = B = C_single = None
    single_time = 0.0

    # --- 1. Single-System Baseline (runs entirely on Rank 0) ---
    if rank == 0:
        random.seed(42)
        A = [[random.randint(1, 9) for _ in range(N)] for _ in range(N)]
        B = [[random.randint(1, 9) for _ in range(N)] for _ in range(N)]

        start_single = time.perf_counter()
        C_single = multiply_matrices(A, B)
        single_time = time.perf_counter() - start_single

    # Sync both processes before starting the distributed timer
    comm.Barrier()

    # --- 2. Distributed Run Across 2 Processes (10 rows each for 20x20) ---
    if rank == 0:
        start_dist = time.perf_counter()

        mid = N // 2
        A_part1 = A[:mid]   # First 10 rows (for N=20)
        A_part2 = A[mid:]   # Remaining 10 rows (for N=20)

        # Send second half of A and full B to Process 1
        comm.send((A_part2, B), dest=1, tag=1)

        # Process 0 computes the first half while Process 1 computes the second half
        C_part1 = multiply_matrices(A_part1, B)

        # Receive Process 1's partial result and merge
        C_part2 = comm.recv(source=1, tag=2)
        C_dist = C_part1 + C_part2

        dist_time = time.perf_counter() - start_dist

        # --- 3. Verify Correctness & Display Time Comparison ---
        is_exact_match = (C_single == C_dist)

        print(f"=== Matrix Multiplication Comparison ({N} x {N}) ===")
        print(f"Work split              : {len(A_part1)} rows on Process 0 ({host}) + {len(A_part2)} rows on Process 1")
        print(f"Single-system time      : {single_time * 1000:.4f} ms")
        print(f"Distributed + merge time: {dist_time * 1000:.4f} ms")
        print(f"Results match exactly   : {is_exact_match}")
        print("\nSample output (top-left 3x3 of merged result):")
        for row in C_dist[:3]:
            print(" ", row[:3])

    elif rank == 1:
        # Receive assigned rows of A and full matrix B from Process 0
        A_part2, B = comm.recv(source=0, tag=1)

        # Multiply assigned half and send partial result back to Process 0
        C_part2 = multiply_matrices(A_part2, B)
        comm.send(C_part2, dest=0, tag=2)


if __name__ == "__main__":
    main()