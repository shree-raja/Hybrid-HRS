# Measured results

Byte miss / request miss, percent. Lower is better. One seed.

## Wikipedia 2018

256,852,224 requests.

| Policy | 16 GiB | 32 GiB | 64 GiB | 128 GiB |
|---|---|---|---|---|
| LRU | 75.21 / 35.62 | 66.66 / 28.36 | 56.71 / 21.37 | 46.00 / 15.16 |
| FIFO | 77.76 / 39.76 | 70.13 / 32.80 | 61.04 / 25.81 | 50.95 / 19.27 |
| LFU | 65.56 / 25.85 | 57.72 / 20.69 | 48.77 / 15.76 | 39.45 / 11.50 |
| SIEVE | 64.13 / 24.46 | 56.54 / 19.81 | 48.14 / 15.40 | 39.22 / 11.43 |
| HR | 63.73 / 23.73 | 56.21 / 19.55 | 48.02 / 15.23 | 39.08 / 11.14 |
| HRS | 63.03 / 23.17 | 55.94 / 19.09 | 47.62 / 15.05 | 38.56 / 10.91 |

HRS is best at every size.

## Wikimedia 2019 upload

First 10,000,000 requests of cache-u-00.

| Policy | 2.06 GiB | 4.11 GiB | 10.28 GiB | 20.56 GiB |
|---|---|---|---|---|
| LRU | 88.05 / 77.65 | 84.26 / 71.94 | 77.41 / 61.99 | 70.93 / 53.05 |
| FIFO | 89.04 / 79.79 | 85.61 / 74.56 | 79.55 / 65.66 | 73.65 / 57.55 |
| LFU | 84.38 / 70.07 | 80.47 / 64.29 | 72.99 / 54.38 | 66.25 / 46.44 |
| SIEVE | 82.93 / 68.35 | 78.87 / 62.61 | 72.25 / 53.85 | 66.25 / 46.44 |
| HR | 84.53 / 69.76 | 78.76 / 61.39 | 71.31 / 51.53 | 66.03 / 45.81 |
| HRS | 81.36 / 63.67 | 77.62 / 57.70 | 71.83 / 49.02 | 66.50 / 44.11 |

HRS is best on both misses at 2.06 and 4.11 GiB. HR has the lower byte miss at the two larger sizes.

## Wikipedia 2019 text

9,826,681 requests, one day of cache-t-00.

| Policy | 0.61 GiB | 1.22 GiB | 3.04 GiB | 6.08 GiB |
|---|---|---|---|---|
| LRU | 74.19 / 79.82 | 65.70 / 73.35 | 52.19 / 62.21 | 41.58 / 52.49 |
| FIFO | 76.70 / 81.55 | 69.16 / 75.70 | 56.97 / 65.65 | 46.83 / 56.53 |
| LFU | 71.42 / 80.28 | 62.70 / 73.55 | 48.71 / 61.42 | 38.09 / 50.72 |
| SIEVE | 65.25 / 74.60 | 56.66 / 67.71 | 44.40 / 56.62 | 35.75 / 47.84 |
| HR | 65.57 / 75.24 | 57.54 / 68.48 | 45.93 / 57.88 | 37.06 / 48.79 |
| HRS | 64.34 / 74.98 | 56.35 / 68.42 | 44.79 / 57.71 | 36.10 / 48.55 |

HRS beats HR at every size. SIEVE has the lower request miss at every size.

## Twitter cluster52

First 10,000,000 requests.

| Policy | 3.1 MiB | 6.3 MiB | 15.7 MiB | 31.4 MiB |
|---|---|---|---|---|
| LRU | 35.24 / 38.97 | 30.84 / 34.22 | 24.99 / 28.17 | 20.30 / 23.47 |
| FIFO | 38.05 / 41.86 | 33.59 / 37.12 | 27.63 / 30.96 | 23.08 / 26.24 |
| LFU | 45.79 / 50.72 | 40.41 / 45.08 | 33.14 / 37.72 | 27.15 / 31.70 |
| SIEVE | 33.68 / 37.30 | 28.78 / 32.35 | 23.03 / 26.40 | 19.13 / 22.38 |
| HR | 37.61 / 41.42 | 32.89 / 36.44 | 26.13 / 29.74 | 21.71 / 25.39 |
| HRS | 34.72 / 38.36 | 29.44 / 33.11 | 23.40 / 26.81 | 19.33 / 22.58 |

SIEVE is best at every size. HRS is second.

## Cost

Wikipedia 2019 text, 9.8M requests, 3.04 GiB. Four process threads. HRS scores misses only. OpenMP is the tree fit, not the eviction rule.

| Policy | Wall | Train | Predict | vs SIEVE | vs HR |
|---|---|---|---|---|---|
| SIEVE | 12.6 s | — | — | 1.0× | — |
| HR | 96.7 s | 29.4 s | 37.0 s | 7.7× | 1.00× |
| HRS | 102.7 s | 49.8 s | 17.6 s | 8.2× | 1.06× |

HRS cannot beat SIEVE on CPU. A SIEVE hit is one bit.
