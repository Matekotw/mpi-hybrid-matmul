# MPI + OpenMP: mnożenie macierzy na dwóch laptopach

Hybrydowe mnożenie macierzy C = A·B (`double`) na małym klastrze z dwóch laptopów połączonych kablem:

- **MPI** dzieli wiersze A między procesy (`MPI_Scatterv`), B jest rozsyłane do wszystkich (`MPI_Bcast`),
  wyniki zbiera `MPI_Gatherv`,
- **OpenMP** dzieli pracę procesu na wątki,
- **wektoryzacja** – wewnętrzna pętla ma ciągły dostęp do pamięci, więc kompilator generuje SIMD.

Podział wierszy można ustawić **wagami**, żeby mocniejszy komputer dostał więcej pracy
(laptopy mają różną wydajność, a przy podziale 50/50 szybszy czeka na wolniejszego).

## Program

```
mpirun ... ./matrix_vec N tryb [waga0 waga1 ...]
```

| Argument | Znaczenie |
|---|---|
| `N` | rozmiar macierzy (domyślnie 5000) |
| `tryb` | `ijk` – naiwna kolejność pętli, `ikj` – kolejność przyjazna dla cache, `blok` – ikj z kafelkami 64×64 |
| `wagi` | część pracy dla każdego procesu, np. `2 1` = 2/3 i 1/3 (domyślnie po równo) |

B jest macierzą jednostkową, więc poprawny wynik to C = A – program to sprawdza.
Dla każdego procesu wypisuje komputer, liczbę wierszy, wątki, czas liczenia i czas czekania na najwolniejszy proces,
a do tego czasy scatter / bcast / gather, czas całkowity i GFLOPS.

Przykładowy wydruk:

```
N=5000  tryb=blok  procesy MPI=2
rank komputer     wiersze  watki   liczenie   czekanie
0    cyborg          3750     10     ...s       ...s
1    laptopi5        1250      4     ...s       ...s
scatter A : ...
bcast B   : ...
obliczenia: ...  (z czekaniem na najwolniejszy proces)
gather C  : ...
RAZEM     : ...
GFLOPS    : ...
test C==A : OK
```

## Kompilacja

Każdy komputer kompiluje u siebie, bo `-march=native` dobiera instrukcje do konkretnego procesora
(i5-1035G1 ma AVX-512, i7-12650H tylko AVX2 – binarka z jednego mogłaby nie ruszyć na drugim).

```bash
make              # matrix_vec (z SIMD) i matrix_novec (bez wektoryzacji)
make vec-report   # które pętle zostały zwektoryzowane
```

## Konfiguracja klastra

Sprzęt: MSI Cyborg (i7-12650H, 6P + 4E rdzeni) i laptop z i5-1035G1, oba z Ubuntu 24.04 uruchomionym z pendrive'a
(tryb Live – nic nie instaluje się na dysku). Dane MPI idą kablem Ethernet, Wi-Fi służy tylko do instalacji pakietów.

| Komputer | Nazwa | Adres |
|---|---|---|
| i7-12650H | `cyborg` (rank 0, stąd uruchamiany jest `mpirun`) | <IP_CYBORG> |
| i5-1035G1 | `laptopi5` | <IP_LAPTOPI5> |

`<IP_CYBORG>`, `<IP_LAPTOPI5>` i `<SIEC>` trzeba zastąpić adresami z własnej sieci – dowolna prywatna podsieć
/24 (np. `192.168.x.0/24`), byle inna niż ta, w której jest Wi-Fi.

### 1. Pakiety (na obu)

```bash
sudo apt update
sudo apt install -y build-essential openmpi-bin libopenmpi-dev openssh-server iperf3 ethtool htop
sudo systemctl start ssh
powerprofilesctl set performance
```

W trybie Live użytkownik na obu komputerach nazywa się tak samo (`ubuntu`), czego MPI wymaga.
Trzeba mu tylko raz ustawić hasło (`sudo passwd ubuntu`), żeby skopiować klucz SSH.

### 2. Nazwy komputerów (na obu)

```bash
sudo hostnamectl set-hostname cyborg      # albo laptopi5 na drugim
echo "<IP_CYBORG>   cyborg"   | sudo tee -a /etc/hosts
echo "<IP_LAPTOPI5> laptopi5" | sudo tee -a /etc/hosts
```

### 3. Sieć przez kabel

Nazwę karty przewodowej sprawdza się przez `ip link` (zaczyna się od `en`, np. `enp3s0`).
Adres ustawiam przez `nmcli`, bo NetworkManager w Ubuntu Desktop kasuje adresy ustawione ręcznie przez `ip addr`.

```bash
# cyborg
sudo nmcli con add type ethernet ifname enp3s0 con-name mpi ipv4.method manual ipv4.addresses <IP_CYBORG>/24
sudo nmcli con up mpi
# laptopi5 – to samo z adresem <IP_LAPTOPI5>/24
```

Test:

```bash
ping -c 4 laptopi5
sudo ethtool enp3s0 | grep Speed    # 1000Mb/s
iperf3 -s                           # na laptopi5
iperf3 -c laptopi5                  # na cyborg, ok. 935 Mbit/s przy łączu 1 Gb/s
```

### 4. SSH bez hasła (na cyborg)

```bash
ssh-keygen -t ed25519
ssh-copy-id laptopi5
ssh laptopi5 hostname     # ma wypisać laptopi5 bez pytania o hasło
```

### 5. Kod na oba komputery

```bash
mkdir -p ~/mpi                                  # na obu
scp ~/mpi/matrix_hybrid.c ~/mpi/Makefile laptopi5:~/mpi/
make                                            # na obu, każdy u siebie
```

Pliki `hosts/hosts_X_Y` dają cyborgowi X slotów, a laptopi5 Y slotów. MPI zapełnia sloty w kolejności z pliku,
więc cyborg dostaje rank 0.

## Pomiary

We wszystkich pomiarach z OpenMP potrzebne jest `--bind-to none` – bez tego OpenMPI przypina proces
do jednego rdzenia i wszystkie wątki OpenMP tłoczą się na nim.
`--mca btl_tcp_if_include <SIEC>/24` wymusza przesyłanie danych kablem, a nie przez Wi-Fi.

**1. Czy dwa komputery są szybsze niż jeden** (1 wątek, `ikj`, porównanie z szybszym laptopem):

```bash
for n in 1000 2000 3000 5000 7000; do
  mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_vec $n ikj | grep RAZEM
  mpirun -np 2 --hostfile hosts/hosts_1_1 --bind-to none -x OMP_NUM_THREADS=1 \
    --mca btl_tcp_if_include <SIEC>/24 ./matrix_vec $n ikj 2 1 | grep RAZEM
done
```

Obliczenia rosną jak N³, a komunikacja jak N², więc poniżej pewnego N dwa komputery są wolniejsze od jednego.
Przy laptopach o mocy 2:1 maksymalne przyspieszenie to 1.5×, a nie 2×.

**2. Cache – kolejność pętli:**

```bash
for m in ijk ikj blok; do
  mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_vec 2000 $m | grep -E "obliczenia|GFLOPS"
done
```

**3. Wektoryzacja:**

```bash
mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_novec 2000 ikj | grep GFLOPS
mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=1 ./matrix_vec   2000 ikj | grep GFLOPS
```

**4. Skalowanie OpenMP:**

```bash
for t in 1 2 4 6 8 10 12 16; do
  mpirun -np 1 --bind-to none -x OMP_NUM_THREADS=$t ./matrix_vec 5000 blok | grep -E "obliczenia|GFLOPS"
done
```

**5. Hybryda MPI + OpenMP** – różna liczba wątków na każdym komputerze i podział pracy 3:1:

```bash
mpirun --bind-to none --mca btl_tcp_if_include <SIEC>/24 \
  -np 1 --host cyborg   -x OMP_NUM_THREADS=10 ./matrix_vec 8000 blok 3 1 : \
  -np 1 --host laptopi5 -x OMP_NUM_THREADS=4  ./matrix_vec 8000 blok 3 1
```

## Gdy coś nie działa

| Objaw | Przyczyna / rozwiązanie |
|---|---|
| `mpirun` zawiesza się | firewall – `sudo ufw disable` |
| brak połączenia | `ping laptopi5`, sprawdzić kabel i adres w `nmcli con show mpi` |
| pyta o hasło | SSH bez hasła nie jest skonfigurowane (krok 4) |
| `Illegal instruction` na drugim laptopie | binarka skompilowana na innym procesorze – `make` na każdym osobno |
| słaby wynik z wieloma wątkami | brak `--bind-to none` |

## Licencja

MIT – szczegóły w pliku [LICENSE](LICENSE).
