// Mnożenie macierzy C = A * B: MPI (podział wierszy) + OpenMP (wątki) + wektoryzacja.
// Użycie: mpirun ... ./matrix_hybrid N tryb [waga0 waga1 ...]
//   tryb: ijk  - naiwna kolejność pętli (słabe wykorzystanie cache)
//         ikj  - kolejność przyjazna dla cache (jak w matrix_mpi.c)
//         blok - ikj z podziałem na bloki 64x64 (jeszcze lepszy cache)
//   wagi: ile pracy dostaje każdy proces, np. "2 1" = 2/3 i 1/3 (domyślnie po równo)
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define BS 64

static void mul_ijk(int rows, int n, const double *restrict a, const double *restrict b, double *restrict c)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < n; j++) {
            double s = 0;
            for (int k = 0; k < n; k++)
                s += a[(size_t)i * n + k] * b[(size_t)k * n + j];  // skoki po kolumnie B
            c[(size_t)i * n + j] = s;
        }
}

static void mul_ikj(int rows, int n, const double *restrict a, const double *restrict b, double *restrict c)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++) {
        double *ci = c + (size_t)i * n;
        memset(ci, 0, n * sizeof(double));
        for (int k = 0; k < n; k++) {
            double aik = a[(size_t)i * n + k];
            const double *bk = b + (size_t)k * n;
            for (int j = 0; j < n; j++)      // ciągły dostęp do pamięci - kompilator to wektoryzuje
                ci[j] += aik * bk[j];
        }
    }
}

static void mul_blok(int rows, int n, const double *restrict a, const double *restrict b, double *restrict c)
{
    memset(c, 0, (size_t)rows * n * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < rows; ii += BS)
        for (int kk = 0; kk < n; kk += BS)
            for (int jj = 0; jj < n; jj += BS) {
                int ie = ii + BS < rows ? ii + BS : rows;
                int ke = kk + BS < n ? kk + BS : n;
                int je = jj + BS < n ? jj + BS : n;
                // blok 64x64 z B (32 KB) mieści się w cache i jest używany wielokrotnie
                for (int i = ii; i < ie; i++)
                    for (int k = kk; k < ke; k++) {
                        double aik = a[(size_t)i * n + k];
                        for (int j = jj; j < je; j++)
                            c[(size_t)i * n + j] += aik * b[(size_t)k * n + j];
                    }
            }
}

int main(int argc, char **argv)
{
    int prov, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = argc > 1 ? atoi(argv[1]) : 5000;
    const char *mode = argc > 2 ? argv[2] : "ikj";

    // Podział wierszy według wag (reszta trafia do ostatniego procesu)
    double *w = malloc(size * sizeof(double)), wsum = 0;
    for (int p = 0; p < size; p++) {
        w[p] = argc > 3 + p ? atof(argv[3 + p]) : 1.0;
        wsum += w[p];
    }
    int *rows = malloc(size * sizeof(int)), *cnt = malloc(size * sizeof(int)), *off = malloc(size * sizeof(int));
    int used = 0;
    for (int p = 0; p < size; p++) {
        rows[p] = p == size - 1 ? n - used : (int)(n * w[p] / wsum);
        cnt[p] = rows[p] * n;
        off[p] = used * n;
        used += rows[p];
    }

    double *A = NULL, *C = NULL;
    double *B = malloc((size_t)n * n * sizeof(double));
    double *a = malloc((size_t)rows[rank] * n * sizeof(double) + 1);
    double *c = malloc((size_t)rows[rank] * n * sizeof(double) + 1);

    if (rank == 0) {
        A = malloc((size_t)n * n * sizeof(double));
        C = malloc((size_t)n * n * sizeof(double));
        for (size_t i = 0; i < (size_t)n * n; i++) A[i] = (double)(i % 1000) / 1000.0;
        memset(B, 0, (size_t)n * n * sizeof(double));
        for (int i = 0; i < n; i++) B[(size_t)i * n + i] = 1.0;   // B = macierz jednostkowa, więc C = A
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    MPI_Scatterv(A, cnt, off, MPI_DOUBLE, a, cnt[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    MPI_Bcast(B, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    if (!strcmp(mode, "ijk"))       mul_ijk(rows[rank], n, a, B, c);
    else if (!strcmp(mode, "blok")) mul_blok(rows[rank], n, a, B, c);
    else                            mul_ikj(rows[rank], n, a, B, c);
    double t3 = MPI_Wtime();

    MPI_Barrier(MPI_COMM_WORLD);       // czekanie na najwolniejszy proces mierzymy osobno
    double t4 = MPI_Wtime();
    MPI_Gatherv(c, cnt[rank], MPI_DOUBLE, C, cnt, off, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t5 = MPI_Wtime();

    // Raport z każdego procesu: nazwa komputera, wiersze, wątki, czas liczenia i czekania
    char host[MPI_MAX_PROCESSOR_NAME];
    int len;
    MPI_Get_processor_name(host, &len);
    double my[2] = { t3 - t2, t4 - t3 };
    double *all = rank == 0 ? malloc(2 * size * sizeof(double)) : NULL;
    char *hosts = rank == 0 ? malloc(size * MPI_MAX_PROCESSOR_NAME) : NULL;
    int *thr = rank == 0 ? malloc(size * sizeof(int)) : NULL;
    int nt = omp_get_max_threads();
    MPI_Gather(my, 2, MPI_DOUBLE, all, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Gather(&nt, 1, MPI_INT, thr, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double err = 0;
        for (size_t i = 0; i < (size_t)n * n; i++) err = fmax(err, fabs(C[i] - A[i]));

        printf("N=%d  tryb=%s  procesy MPI=%d\n", n, mode, size);
        printf("%-4s %-12s %7s %6s %10s %10s\n", "rank", "komputer", "wiersze", "watki", "liczenie", "czekanie");
        for (int p = 0; p < size; p++)
            printf("%-4d %-12s %7d %6d %9.3fs %9.3fs\n", p, hosts + p * MPI_MAX_PROCESSOR_NAME,
                   rows[p], thr[p], all[2 * p], all[2 * p + 1]);
        printf("scatter A : %8.3f s\n", t1 - t0);
        printf("bcast B   : %8.3f s\n", t2 - t1);
        printf("obliczenia: %8.3f s  (z czekaniem na najwolniejszy proces)\n", t4 - t2);
        printf("gather C  : %8.3f s\n", t5 - t4);
        printf("RAZEM     : %8.3f s\n", t5 - t0);
        printf("GFLOPS    : %8.2f\n", 2.0 * n * n * (double)n / (t4 - t2) / 1e9);
        printf("test C==A : %s (max blad %.1e)\n", err < 1e-12 ? "OK" : "BLAD", err);
    }

    MPI_Finalize();
    return 0;
}
