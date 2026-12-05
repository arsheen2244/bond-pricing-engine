Environment: Intel64 Family 6 Model 140 Stepping 2, GenuineIntel (8 logical CPUs), RAM 15.7 GB, Windows-11-10.0.26300-SP0, Python 3.12.2, NumPy 2.5.5, seed 20261204

| Single-bond latency | p50 (us) | p95 (us) | p99 (us) | runs |
|---|---:|---:|---:|---:|
| API price() from yield, warm cache | 8.4 | 16.5 | 22.6 | 10000 |
| API yield from clean price, warm cache | 24.4 | 47.5 | 88.7 | 10000 |
| vectorized kernel, batch of 1 | 116.3 | 219.3 | 365.9 | 10000 |
| API price(), cold (schedule rebuilt) | 257.9 | 469.6 | 632.5 | 1000 |
| oracle price+greeks (Decimal) | 121.4 | 164.6 | 294.6 | 500 |

| Batch size | price+Greeks (bonds/s) | yield solve+Greeks (bonds/s) |
|---:|---:|---:|
| 1,000 | 972,952 | 123,242 |
| 100,000 | 1,067,719 | 123,032 |
| 1,000,000 | 1,021,686 | 120,652 |

| Baseline (price+Greeks) | bonds/s | vectorized speedup |
|---|---:|---:|
| Naive Python loop | 101,618 | 9x |
| Decimal oracle | 8,226 | 111x |

| End-to-end (term sheet -> price) | workers | secs | bonds/s |
|---:|---:|---:|---:|
| 5,000 | 1 | 4.15 | 1,203 |
| 5,000 | 8 | 4.05 | 1,236 |
