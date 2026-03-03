# Parallel Matrix Multiplication

A simple Python program comparing serial and parallel matrix multiplication using `multiprocessing` and `numpy`.

## Setup

Install the dependencies using `uv`:

```bash
uv install
```

## Running

Run the program with `uv`:

```bash
uv run main.py
```

## Example Output

```text
menghasilkan dua matriks 400x400...
melakukan perkalian serial (optimasi numpy)...
durasi serial: 0.0005 detik
melakukan perkalian paralel menggunakan 8 proses...
durasi paralel: 0.2794 detik
perbedaan maksimum hasil: 2.98e-13
verifikasi berhasil: hasilnya cocok!
```
