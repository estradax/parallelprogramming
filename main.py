import multiprocessing
import numpy as np
import time


def multiply_row(args):
    row_idx, matrix_a, matrix_b = args
    row = matrix_a[row_idx]
    result_row = np.zeros(matrix_b.shape[1])
    for j in range(matrix_b.shape[1]):
        result_row[j] = np.dot(row, matrix_b[:, j])
    return result_row


def parallel_matrix_multiply(A, B, num_processes=None):
    if num_processes is None:
        num_processes = multiprocessing.cpu_count()

    with multiprocessing.Pool(processes=num_processes) as pool:
        args = [(i, A, B) for i in range(A.shape[0])]
        result_rows = pool.map(multiply_row, args)

    return np.array(result_rows)


def serial_matrix_multiply(A, B):
    return np.dot(A, B)


def main():
    size = 400
    print(f"menghasilkan dua matriks {size}x{size}...")

    A = np.random.rand(size, size)
    B = np.random.rand(size, size)

    print("melakukan perkalian serial (optimasi numpy)...")
    start_time = time.time()
    res_serial = serial_matrix_multiply(A, B)
    serial_duration = time.time() - start_time
    print(f"durasi serial: {serial_duration:.4f} detik")

    print(
        f"melakukan perkalian paralel menggunakan {multiprocessing.cpu_count()} proses..."
    )
    start_time = time.time()
    res_parallel = parallel_matrix_multiply(A, B)
    parallel_duration = time.time() - start_time
    print(f"durasi paralel: {parallel_duration:.4f} detik")

    diff = np.max(np.abs(res_serial - res_parallel))
    print(f"perbedaan maksimum hasil: {diff:.2e}")

    if diff < 1e-10:
        print("verifikasi berhasil: hasilnya cocok!")
    else:
        print("verifikasi gagal: hasilnya berbeda secara signifikan.")


if __name__ == "__main__":
    main()
