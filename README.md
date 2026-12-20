# MPI + OpenMP: matrix multiplication on two laptops

[Wersja polska](README.pl.md)

Hybrid matrix multiplication C = A·B (`double`) on a small cluster of two laptops connected with an Ethernet cable:

- **MPI** splits the rows of A between processes (`MPI_Scatterv`), B is broadcast to everyone (`MPI_Bcast`),
  results are collected with `MPI_Gatherv`,
- **OpenMP** splits each process's work across threads,
- **vectorisation** – the inner loop has contiguous memory access, so the compiler generates SIMD code.

The row split can be set with **weights**, so the faster machine gets more work
(the laptops differ in performance, and with a 50/50 split the faster one just waits for the slower one).

## Usage

```
mpirun ... ./matrix_vec N mode [weight0 weight1 ...]
```

| Argument | Meaning |
|---|---|
| `N` | matrix size (default 5000) |
| `mode` | `ijk` – naive loop order, `ikj` – cache-friendly order, `blok` – ikj with 64×64 tiles |
| `weights` | share of work per process, e.g. `2 1` = 2/3 and 1/3 (equal by default) |

B is the identity matrix, so the correct result is C = A – the program checks this.
For every process it prints the host, number of rows, threads, compute time and time spent waiting for the slowest process,
plus scatter / bcast / gather times, total time and GFLOPS (console output is in Polish).

## Build

Each machine compiles locally, because `-march=native` targets that specific CPU
(the i5-1035G1 has AVX-512, the i7-12650H only AVX2 – a binary built on one might not run on the other).

```bash
make              # matrix_vec (with SIMD) and matrix_novec (no vectorisation)
make vec-report   # which loops were vectorised
```

## Cluster setup

Hardware: MSI Cyborg (i7-12650H, 6P + 4E cores) and a laptop with an i5-1035G1, both running Ubuntu 24.04 from a USB stick
(Live mode – nothing is installed on disk). MPI traffic goes over the Ethernet cable, Wi-Fi is only used to install packages.

| Machine | Hostname | Address |
|---|---|---|
| i7-12650H | `cyborg` (rank 0, `mpirun` is started here) | x.x.x.1 |
| i5-1035G1 | `laptopi5` | x.x.x.2 |

Replace `x.x.x` with the prefix of your own private /24 subnet (e.g. `192.168.50`),
different from the one your Wi-Fi uses.

### 1. Packages (both machines)

```bash
sudo apt update
sudo apt install -y build-essential openmpi-bin libopenmpi-dev openssh-server iperf3 ethtool htop
sudo systemctl start ssh
powerprofilesctl set performance
```

In Live mode both machines have the same user (`ubuntu`), which MPI requires.
It only needs a password set once (`sudo passwd ubuntu`) to copy the SSH key.

### 2. Hostnames (both machines)

```bash
sudo hostnamectl set-hostname cyborg      # or laptopi5 on the other one
echo "x.x.x.1 cyborg"   | sudo tee -a /etc/hosts
echo "x.x.x.2 laptopi5" | sudo tee -a /etc/hosts
```

### 3. Wired network

Find the wired interface with `ip link` (starts with `en`, e.g. `enp3s0`).
I set the address with `nmcli`, because NetworkManager on Ubuntu Desktop wipes addresses set by hand with `ip addr`.

```bash
# cyborg
sudo nmcli con add type ethernet ifname enp3s0 con-name mpi ipv4.method manual ipv4.addresses x.x.x.1/24
sudo nmcli con up mpi
# laptopi5 – same with x.x.x.2/24
```

Test:

```bash
ping -c 4 laptopi5
sudo ethtool enp3s0 | grep Speed    # 1000Mb/s
iperf3 -s                           # on laptopi5
iperf3 -c laptopi5                  # on cyborg, ~935 Mbit/s on a 1 Gb/s link
```

### 4. Passwordless SSH (on cyborg)

```bash
ssh-keygen -t ed25519
ssh-copy-id laptopi5
ssh laptopi5 hostname     # should print laptopi5 without asking for a password
```

### 5. Code on both machines

```bash
mkdir -p ~/mpi                                  # on both
scp ~/mpi/matrix_hybrid.c ~/mpi/Makefile laptopi5:~/mpi/
make                                            # on both, each locally
```

The `hosts/hosts_X_Y` files give cyborg X slots and laptopi5 Y slots. MPI fills slots in file order,
so cyborg gets rank 0.

## Experiments

Every run with OpenMP needs `--bind-to none` – otherwise OpenMPI pins the process
to a single core and all OpenMP threads end up fighting over it.
`--mca btl_tcp_if_include x.x.x.0/24` forces MPI traffic over the cable instead of Wi-Fi.

**1. Are two machines faster than one** (1 thread, `ikj`, compared against the faster laptop):

```bash
for n in 1000 2000 3000 5000 7000; do
  mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_vec $n ikj | grep RAZEM
  mpirun -np 2 --hostfile hosts/hosts_1_1 --bind-to none -x OMP_NUM_THREADS=1 \
    --mca btl_tcp_if_include x.x.x.0/24 ./matrix_vec $n ikj 2 1 | grep RAZEM
done
```

Computation grows as N³ and communication as N², so below some N two machines are slower than one.
With laptops of 2:1 relative speed the maximum possible speedup is 1.5×, not 2×.

**2. Cache – loop order:**

```bash
for m in ijk ikj blok; do
  mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_vec 2000 $m | grep -E "obliczenia|GFLOPS"
done
```

**3. Vectorisation:**

```bash
mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_novec 2000 ikj | grep GFLOPS
mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_vec   2000 ikj | grep GFLOPS
```

**4. OpenMP scaling:**

```bash
for t in 1 2 4 6 8 10 12 16; do
  mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=$t ./matrix_vec 5000 blok | grep -E "obliczenia|GFLOPS"
done
```

**5. Hybrid MPI + OpenMP** – a different thread count on each machine and a 3:1 work split:

```bash
mpirun --bind-to none --mca btl_tcp_if_include x.x.x.0/24 \
  -np 1 --host cyborg   -x OMP_NUM_THREADS=10 ./matrix_vec 8000 blok 3 1 : \
  -np 1 --host laptopi5 -x OMP_NUM_THREADS=4  ./matrix_vec 8000 blok 3 1
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `mpirun` hangs | firewall – `sudo ufw disable` |
| no connection | `ping laptopi5`, check the cable and the address in `nmcli con show mpi` |
| asks for a password | passwordless SSH is not set up (step 4) |
| `Illegal instruction` on the other laptop | binary built on a different CPU – run `make` on each machine |
| poor results with many threads | missing `--bind-to none` |

## License

MIT – see [LICENSE](LICENSE).
