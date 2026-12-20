CC     = mpicc
SRC    = matrix_hybrid.c
LDLIBS = -lm

all: matrix_vec matrix_novec

# pełna optymalizacja z wektoryzacją pod lokalny procesor
matrix_vec: $(SRC)
	$(CC) -O3 -march=native -fopenmp -o $@ $< $(LDLIBS)

# bez wektoryzacji - do porównania
matrix_novec: $(SRC)
	$(CC) -O2 -fno-tree-vectorize -fopenmp -o $@ $< $(LDLIBS)

# raport, które pętle zostały zwektoryzowane
vec-report: $(SRC)
	$(CC) -O3 -march=native -fopenmp -fopt-info-vec-optimized -c $< -o /dev/null

clean:
	rm -f matrix_vec matrix_novec *.o

.PHONY: all clean vec-report
