# #668 Q2: heap by build phase

A counting global allocator (`heap_mark`, every heap byte of the process, within's included) prints at each phase the bytes live after it and the peak reached during it. Columns: MB of live heap each group of phases adds; the solve's transient above what is live; the heap peak during the build and over the whole run; max RSS. Within's LSMR (`WLSMR=1`), 1M rows, one run per arm (heap bytes are deterministic up to scheduling; the Schwarz build's transient varies by up to ~25 MB). cand = islands whole, windows τ = 0.1.

| run | its | input | Schwarz | spike system | build state | Z, SZ | S₀ | factor | solve transient | build peak | process peak | RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m001_ns schwarz | 1256 | 36.0 | 39.6 | 40.1 | 0.0 | 0.0 | 0.0 | 0.0 | 35.4 | 123.8 | 151.1 | 194 |
| m001_ns cand | 1 | 36.0 | 39.6 | 40.1 | 10.7 | 11.4 | 4.0 | -0.5 | 34.8 | 148.3 | 176.1 | 240 |
| m001_ns isl0.1 | 64 | 36.0 | 39.6 | 40.1 | 16.9 | 7.2 | -1.1 | 0.0 | 34.8 | 142.6 | 173.5 | 220 |
| m05_ns schwarz | 2509 | 36.0 | 40.6 | 40.4 | 0.0 | 0.0 | 0.0 | 0.0 | 36.3 | 125.0 | 153.3 | 215 |
| m05_ns cand | 36 | 36.0 | 40.6 | 40.4 | 30.7 | 19.0 | 5.3 | 4.2 | 35.4 | 185.5 | 211.6 | 269 |
| m05_ns isl0.1 | 63 | 36.0 | 40.6 | 40.4 | 28.6 | 14.3 | -0.6 | 5.2 | 35.5 | 168.2 | 200.0 | 267 |
| m05_ns win1e-2 | 65 | 36.0 | 40.6 | 40.4 | 30.3 | 16.8 | 3.4 | -0.6 | 35.5 | 177.0 | 202.4 | 275 |
| m05_et schwarz | 234 | 36.0 | 39.4 | 40.4 | 0.0 | 0.0 | 0.0 | 0.0 | 36.3 | 123.7 | 152.1 | 214 |
| m05_et cand | 32 | 36.0 | 39.4 | 40.4 | 29.4 | 16.5 | 2.4 | -0.3 | 35.5 | 172.1 | 199.3 | 268 |
| s1e4_ns schwarz | 510 | 36.0 | 125.8 | 41.8 | 0.0 | 0.0 | 0.0 | 0.0 | 40.8 | 376.3 | 376.3 | 609 |
| s1e4_ns cand | 202 | 36.0 | 125.8 | 41.8 | 40.2 | 27.4 | -6.0 | 0.0 | 39.9 | 390.3 | 390.3 | 715 |
| s1e4_et schwarz | 28 | 36.0 | 68.6 | 41.9 | 0.0 | 0.0 | 0.0 | 0.0 | 39.5 | 297.8 | 297.8 | 375 |
| s1e4_et cand | 28 | 36.0 | 68.6 | 41.9 | 42.6 | 20.1 | -4.0 | 0.0 | 38.0 | 272.9 | 272.9 | 462 |

## Corrections (audit of #668)

- The sorted cells' 376 → 390 MB heap peak rise falls inside within's Schwarz build phase, before
  any coarse phase runs; it is that build's run-to-run variance (up to ~25 MB). The coarse space adds
  nothing to the sorted peak.
- The factor column is net of S₀, which `Factor::new` consumes, and the windows are dropped after
  the local test. So the apply set (Z, SZ, factor) is about 15 / 29 MB on the mobility cells, not
  11 / 23, and a lean build puts the coarse space at about +13% / +25% on the peak, not +10% / +21%.
