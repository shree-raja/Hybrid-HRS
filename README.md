# HRS — Hazard-Rate SIEVE

A cache eviction policy: one SIEVE queue guided by one hazard-rate classifier.

On each request the 32-feature vector is updated and the request is appended to the labeling window. A **hit** does not move the object and does not call LightGBM; it keeps one survival pass, or two if the last miss score is at least 0.15. A **miss** is scored once. If the score is below 0.15 the object is refused (no insert, no eviction). Otherwise it is inserted at the head with zero passes. The hand walks from the tail toward the head and evicts the first object with no remaining pass.

When unique bytes in the window reach `clamp(3 × last_hand_sweep, 1C, 8C)`, the window is labelled with a kernel-smoothed Nelson–Aalen hazard (paper look-back) and LightGBM is retrained. Until the first model exists, every miss that fits is admitted (plain SIEVE).

Compared policies: LRU, FIFO, LFU, SIEVE, HR-Cache (`hr`), and HRS (`hrs`).

## Build

Needs CMake, a C++17 compiler, OpenMP, and LightGBM 4.6.

```bash
bash benchmarks/build_on_server.sh
```

That installs LightGBM under `third_party/` with OpenMP, builds `build/hrs_sim` and `build/hrs_selftest` at `-O3`, and runs the self-test.

Or, if LightGBM is already installed at `$LGBM_ROOT`:

```bash
cmake -S . -B build -DLGBM_ROOT="$LGBM_ROOT"
cmake --build build -j
./build/hrs_selftest
```

## Run

Text traces are `timestamp id size` per line. Binary traces are libCacheSim `oracleGeneral` (24-byte records).

```bash
# inspect a file
./build/hrs_sim --stats --trace TRACE --format text

# HRS (defaults: adaptive window, threshold 0.15, miss-only scoring, official sample)
./build/hrs_sim --trace TRACE --format text --policy hrs --cache-bytes BYTES \
  --seed 1 --official-sample 1 --process-threads 4

# SIEVE
./build/hrs_sim --trace TRACE --format text --policy sieve --cache-bytes BYTES --seed 1

# HR-Cache (fixed 3× window, scores every request)
./build/hrs_sim --trace TRACE --format text --policy hr --cache-bytes BYTES \
  --seed 1 --window fixed --official-sample 1 --process-threads 4
```

`--format oracle` reads `oracleGeneral`. `--max-trace-requests N` stops after N parsed requests.

HRS defaults if you pass `--policy hrs` and do not override them:

| Flag | Default |
|---|---|
| `--gate` | 0 |
| `--sticks` | 1 |
| `--admit` | reject |
| `--threshold` | 0.15 |
| `--score-hits` | 0 |
| `--window` | adaptive |
| `--paper-label` | 1 |

## Convert traces

Wikimedia 2019 TSV (text or upload) → oracleGeneral:

```bash
python3 scripts/wiki_text_to_oracle.py cache-t-00.gz wiki2019.oracle --limit 0
```

First N records of an oracleGeneral stream:

```bash
python3 scripts/oracle_prefix.py IN.oracle OUT.oracle --limit 10000000
```

oracleGeneral → `timestamp id size` text (ids that do not fit in 32 bits are renamed densely):

```bash
python3 scripts/oracle_to_text.py IN.oracle OUT.txt
```

## Layout

```
include/hrs/     public headers
src/             simulator, learner, SIEVE/HRS/HR queues, trace I/O
benchmarks/      LightGBM + hrs_sim build
scripts/         trace converters
results/         measured miss-ratio and cost tables
```
