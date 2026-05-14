#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

int read_matrix(const char *filename, int *N_out, double **mat_out)
{
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "[HATA] Dosya acilamadi: %s\n", filename);
        return -1;
    }

    int N;
    char buffer[1024];

    if (fgets(buffer, sizeof(buffer), fp) == NULL) {
        fprintf(stderr, "[HATA] N okunamadi veya dosya bos: %s\n", filename);
        fclose(fp);
        return -1;
    }
    
    if (sscanf(buffer, "%d", &N) != 1) {
        fprintf(stderr, "[HATA] Ilk satirdan N degeri okunamadi: %s\n", filename);
        fclose(fp);
        return -1;
    }

    double *mat = (double *)malloc(N * N * sizeof(double));
    if (!mat) {
        fprintf(stderr, "[HATA] Bellek ayrilamadi.\n");
        fclose(fp);
        return -1;
    }

    for (int i = 0; i < N * N; i++) {
        if (fscanf(fp, "%lf,", &mat[i]) != 1) {
            fprintf(stderr, "[HATA] Matris verisi eksik: %s\n", filename);
            free(mat);
            fclose(fp);
            return -1;
        }
    }

    fclose(fp);
    *N_out   = N;
    *mat_out = mat;
    return 0;
}

int main(int argc, char *argv[])
{
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   
    MPI_Comm_size(MPI_COMM_WORLD, &size);   

    if (argc < 3) {
        if (rank == 0)
            fprintf(stderr, "Kullanim: mpirun -np <P> ./matmul <a.csv> <b.csv>\n");
        MPI_Finalize();
        return 1;
    }

    int    N = 0;
    double *A = NULL, *B = NULL, *C = NULL;

    if (rank == 0) {
        int Na, Nb;
        if (read_matrix(argv[1], &Na, &A) != 0) { MPI_Abort(MPI_COMM_WORLD, 1); }
        if (read_matrix(argv[2], &Nb, &B) != 0) { MPI_Abort(MPI_COMM_WORLD, 1); }

        if (Na != Nb) {
            fprintf(stderr, "[HATA] Matris boyutlari eslesmiyor: %d vs %d\n", Na, Nb);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        N = Na;

        C = (double *)calloc(N * N, sizeof(double));
        if (!C) { fprintf(stderr, "[HATA] C icin bellek yok.\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    }

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0)
        B = (double *)malloc(N * N * sizeof(double));

    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int *sendcounts = (int *)malloc(size * sizeof(int));
    int *displs = (int *)malloc(size * sizeof(int));
    
    int ram = N % size;          
    int base_rows = N / size;   
    int sum = 0;
    
    for (int i = 0; i < size; i++) {
        int rows = base_rows + (i < ram ? 1 : 0);
        sendcounts[i] = rows * N; 
        displs[i] = sum;          
        sum += sendcounts[i];
    }

    int local_rows = sendcounts[rank] / N; 

   
    
    

    double *local_A = (double *)malloc(local_rows * N * sizeof(double));
    double *local_C = (double *)calloc(local_rows * N, sizeof(double));

    double t_start = MPI_Wtime();

    MPI_Scatterv(
        A, sendcounts, displs, MPI_DOUBLE,   
        local_A, sendcounts[rank], MPI_DOUBLE, 
        0, MPI_COMM_WORLD
    );

    for (int i = 0; i < local_rows; i++) {
        for (int k = 0; k < N; k++) {
            double a_ik = local_A[i * N + k];
            if (a_ik == 0.0) continue;        
            for (int j = 0; j < N; j++) {
                local_C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
    
    MPI_Gatherv(
        local_C, sendcounts[rank], MPI_DOUBLE,  
        C, sendcounts, displs, MPI_DOUBLE,  
        0, MPI_COMM_WORLD
    );

    double t_end = MPI_Wtime();
    double t_parallel = t_end - t_start;   

    if (rank == 0) {
        
        printf("N = %d, Toplam Process = %d\n", N, size);
        printf("Paralel sure (Tp) = %.6f saniye\n", t_parallel);
       
        free(A);
        free(C);
    }
        printf("Rank %d: %d \n  ", rank, local_rows );
        
     
    free(B);
    free(local_A);
    free(local_C);
    free(sendcounts);
    free(displs);

    MPI_Finalize();
    return 0;
}