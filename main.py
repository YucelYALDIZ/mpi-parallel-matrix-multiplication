import sys
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()   
size = comm.Get_size()   


def read_matrix(filename: str):
    """
    Dosyadan NxN matris okur.
    Format: ilk satır N, sonraki satırlar N*N sayı.
    Hata durumunda None döner.
    """
    try:
        with open(filename, "r") as f:
            N = int(f.readline().strip())
            data = []
            for line in f:
                data.extend(map(float, line.split()))
        if len(data) != N * N:
            raise ValueError(f"Beklenen {N*N} eleman, bulunan {len(data)}")
        mat = np.array(data, dtype=np.float64).reshape(N, N)
        return N, mat
    except FileNotFoundError:
        print(f"[HATA] Dosya bulunamadi: {filename}", file=sys.stderr)
        return None, None
    except Exception as e:
        print(f"[HATA] {filename} okunurken hata: {e}", file=sys.stderr)
        return None, None


if len(sys.argv) < 3:
    if rank == 0:
        print("Kullanim: mpirun -np <P> python main.py <a.txt> <b.txt>",
              file=sys.stderr)
    comm.Abort(1)


N    = None
A    = None
B    = None

if rank == 0:
    Na, A = read_matrix(sys.argv[1])
    Nb, B = read_matrix(sys.argv[2])

    if A is None or B is None:
        comm.Abort(1)

    if Na != Nb:
        print(f"[HATA] Matris boyutlari eslesmiyor: {Na} vs {Nb}", file=sys.stderr)
        comm.Abort(1)

    N = Na

    
    if N % size != 0:
        print(
            f"[HATA] N={N} ile process sayisi={size} tam bolunmuyor.\n"
            f"       N'yi {size}'in kati yapın veya process sayisini degistirin.",
            file=sys.stderr,
        )
        comm.Abort(1)

N = comm.bcast(N, root=0)

B = comm.bcast(B, root=0)   

rows_per_proc = N // size


if rank == 0:
    
    send_buf = [A[i * rows_per_proc:(i + 1) * rows_per_proc] for i in range(size)]
else:
    send_buf = None

t_start = MPI.Wtime()

local_A = comm.scatter(send_buf, root=0)   

local_C = local_A @ B

gathered = comm.gather(local_C, root=0)   # master: liste of arrays

t_end      = MPI.Wtime()
t_parallel = t_end - t_start  
if rank == 0:
    C = np.vstack(gathered)   # (N, N)

    print(f"N = {N}, Processes = {size}")
    print(f"Paralel sure (Tp) = {t_parallel:.6f} saniye")

    if N <= 8:
        print("\nSonuc matrisi C = A x B:")
        print(np.array2string(C, precision=2, suppress_small=True))