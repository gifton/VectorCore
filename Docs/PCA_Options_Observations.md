# PCA option observations — 30 November 2026

This is a descriptive Release run on one Apple M3 Max (Mac15,9, 48 GiB),
macOS 27.0.1 (26A434), Xcode 27.2 (27B52), Swift 6.4.2, arm64. The process used
the default native linear-algebra provider. AC power, low-power mode off,
thermal state nominal before and after each set of timed repetitions; `pmset` reported no recorded
thermal/performance warnings. These observations do not qualify a release or
establish a performance guarantee. The existing compiler canary remains a
separate release blocker; see [release status](../RELEASE_STATUS.md).

## Reproduce and interpret

Run from this checkout with a new output directory:

```sh
python3 -B Scripts/validation/observe_pca_options.py --output "$PCA_EVIDENCE_ROOT"
```

The [runner](../Scripts/validation/observe_pca_options.py) builds an ordinary-import
[Swift probe](../Scripts/validation/PCAOptionsProbe.swift) in Release, then launches
one fresh process per shape and operation. Each process performs one warm-up
and seven measured calls. The clock covers the public call, including its output
allocation; dataset generation, model preparation for transforms, output
validation/folding and result destruction are outside that interval. Every
returned model array or projection coordinate is consumed after the clock and
checked for finiteness. The retained output fingerprints prevent unobserved
results from serving as timing evidence; they are not an accuracy oracle.

Data are dense, deterministic LCG draws with axis amplitude `1/(j+1)` (training
seed 93, projection seed 119). They are synthetic decaying spectra, not real
embeddings. All cases center, use oversampling 8, two power iterations and sketch
seed 67. Target fits request `0.9` and returned six components at every cap in
this grid. Plain/white transforms use the full fixed-count model, so their output
width is the cap. Fixed and target fits use the same training inputs, but the
reported timing difference includes ordinary run-to-run variation.

Medians and p95 below use milliseconds; p95 is nearest-rank, so with seven samples
it is the maximum. Process peak RSS comes from `/usr/bin/time -l` and includes
runtime, input, model preparation and all eight calls. It is neither a per-call
allocation count nor memory attributable only to whitening. Library/runtime
allocations are included in RSS; no allocation trace was collected.

The [machine-readable record](reviews/2026-11-30-pca-options/observations.json)
retains every timing sample, process peak RSS, thermal states and source/tool
hashes. Library source was at `00ec35074471fd78fd1532b38722cc83815fcdd9`; the
observation tooling was added after that commit and is identified by its own
hashes in the record. Core source hashes were checked unchanged after the run.
Raw build logs and process timing outputs are retained with the implementation's
private evidence. This grid is not the benchmark CLI's comparison schema.

## Fit and repeated projection

Each entry is **median / p95 ms**. Fit rows equal projection rows here.

| n | d | cap | Fixed fit | Target fit | Plain transform | White transform |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 384 | 10 | 1.334 / 1.439 | 1.201 / 1.223 | 0.555 / 0.576 | 0.564 / 0.595 |
| 500 | 384 | 30 | 1.748 / 1.832 | 1.740 / 1.771 | 0.535 / 0.560 | 0.690 / 0.748 |
| 500 | 384 | 50 | 2.717 / 2.803 | 2.862 / 3.211 | 0.528 / 0.533 | 0.813 / 0.919 |
| 500 | 1024 | 10 | 2.635 / 2.969 | 2.619 / 2.874 | 1.296 / 1.404 | 1.333 / 1.383 |
| 500 | 1024 | 30 | 3.979 / 4.077 | 3.997 / 4.099 | 1.256 / 1.284 | 1.392 / 1.443 |
| 500 | 1024 | 50 | 5.889 / 6.030 | 5.984 / 6.199 | 1.315 / 1.352 | 1.591 / 1.726 |
| 5000 | 384 | 10 | 9.481 / 9.517 | 9.446 / 9.669 | 5.263 / 5.368 | 5.647 / 5.935 |
| 5000 | 384 | 30 | 12.706 / 12.862 | 12.669 / 13.062 | 5.332 / 5.450 | 6.893 / 7.201 |
| 5000 | 384 | 50 | 17.593 / 18.209 | 17.211 / 18.044 | 5.621 / 5.765 | 8.110 / 8.262 |
| 5000 | 1024 | 10 | 22.056 / 22.781 | 22.052 / 23.274 | 13.220 / 14.485 | 14.006 / 15.249 |
| 5000 | 1024 | 30 | 26.021 / 27.474 | 27.314 / 27.733 | 14.204 / 14.883 | 14.732 / 16.072 |
| 5000 | 1024 | 50 | 32.517 / 34.134 | 32.630 / 33.764 | 13.552 / 15.020 | 16.781 / 17.157 |

Peak RSS ranges below span all three caps, in MiB (2^20 bytes).

| n | d | Fixed fit | Target fit | Plain transform | White transform |
|---:|---:|---:|---:|---:|---:|
| 500 | 384 | 12.1–12.5 | 12.2–15.3 | 13.1–13.5 | 13.1–13.5 |
| 500 | 1024 | 18.8–20.8 | 18.9–20.9 | 18.5–19.4 | 18.5–19.4 |
| 5000 | 384 | 34.4–40.6 | 34.5–38.9 | 43.3–47.1 | 43.3–47.2 |
| 5000 | 1024 | 74.3–75.7 | 74.3–75.8 | 94.4–95.1 | 94.4–95.1 |

## Fit on a sample, transform more rows

Fit once on 500 rows outside the clock, then repeatedly transform 5,000 new
rows. Entries are median / p95 ms; RSS is the whole process peak.

| d | cap | Plain transform | White transform | Plain / white RSS MiB |
|---:|---:|---:|---:|---:|
| 384 | 10 | 5.233 / 5.454 | 5.763 / 5.869 | 28.7 / 28.3 |
| 384 | 30 | 5.318 / 5.511 | 6.909 / 7.274 | 29.0 / 29.0 |
| 384 | 50 | 5.671 / 5.905 | 8.155 / 8.484 | 30.7 / 30.8 |
| 1024 | 10 | 13.566 / 14.481 | 14.793 / 15.138 | 57.9 / 57.7 |
| 1024 | 30 | 13.571 / 14.645 | 16.271 / 16.841 | 57.5 / 57.5 |
| 1024 | 50 | 13.957 / 15.168 | 16.703 / 17.707 | 59.4 / 59.0 |

In this grid, whitening adds work proportional to the output size, while target
fitting costs about the same as fitting at its cap. Selecting six axes does not
avoid that initial capped factorization. Reusing a sample fit excludes fitting
from later projection calls; it does not establish how representative a sample
is for a particular corpus. The [contract](PCA_Options.md) and its named tests
cover numerical interpretation separately from these cost observations.
