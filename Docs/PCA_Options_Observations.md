# PCA option observations — 30 November 2026

This is a descriptive Release run on one Apple M3 Max (Mac15,9, 48 GiB),
macOS 27.0.1 (26A434), Xcode 27.2 (27B52), Swift 6.4.2, arm64. The process used
the default native linear-algebra provider. AC power, low-power mode off,
thermal state nominal before and after each set of timed repetitions; `pmset` reported no recorded
thermal/performance warnings. These observations do not qualify a release or
establish a performance guarantee. The existing compiler canary remains a
separate release blocker; see [release status](../RELEASE_STATUS.md).

## Reproduce and interpret

Use a clean checkout and a new output directory outside it. The runner records the
revision and worktree status and checks them again before writing the summary.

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
hashes. Library and observation tooling were committed at
`571b63b34e2be84ca216c489a25e535c1f9e3528`. Their hashes are retained in the record;
core source hashes were checked unchanged after the run.
**2026-12-10 record correction.** The archived runner output contains an empty
worktree status. Restoring that field reproduces the original summary byte for byte,
including all 60 measured cases and their seven timing samples.

## Fit and repeated projection

Each entry is **median / p95 ms**. Fit rows equal projection rows here.

| n | d | cap | Fixed fit | Target fit | Plain transform | White transform |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 384 | 10 | 1.395 / 1.515 | 1.157 / 1.238 | 0.547 / 0.579 | 0.570 / 0.577 |
| 500 | 384 | 30 | 1.744 / 1.820 | 1.726 / 1.784 | 0.553 / 0.577 | 0.682 / 0.690 |
| 500 | 384 | 50 | 2.701 / 2.824 | 2.690 / 2.795 | 0.548 / 0.569 | 0.811 / 0.858 |
| 500 | 1024 | 10 | 2.596 / 2.785 | 2.577 / 2.805 | 1.276 / 1.284 | 1.322 / 1.465 |
| 500 | 1024 | 30 | 3.959 / 4.103 | 4.046 / 4.264 | 1.330 / 1.356 | 1.429 / 1.514 |
| 500 | 1024 | 50 | 5.740 / 5.960 | 5.852 / 6.130 | 1.243 / 1.393 | 1.552 / 1.702 |
| 5000 | 384 | 10 | 9.255 / 9.389 | 9.302 / 9.377 | 5.118 / 5.251 | 5.577 / 5.789 |
| 5000 | 384 | 30 | 12.400 / 12.714 | 12.425 / 12.537 | 5.185 / 5.322 | 6.747 / 6.882 |
| 5000 | 384 | 50 | 17.296 / 17.816 | 17.175 / 17.547 | 5.667 / 5.926 | 7.900 / 8.095 |
| 5000 | 1024 | 10 | 21.605 / 23.354 | 22.983 / 24.261 | 14.138 / 14.409 | 13.574 / 14.797 |
| 5000 | 1024 | 30 | 25.607 / 26.185 | 26.759 / 26.811 | 14.128 / 14.358 | 14.568 / 15.741 |
| 5000 | 1024 | 50 | 31.092 / 32.413 | 31.743 / 32.808 | 13.207 / 14.330 | 16.033 / 17.295 |

Peak RSS ranges below span all three caps, in MiB (2^20 bytes).

| n | d | Fixed fit | Target fit | Plain transform | White transform |
|---:|---:|---:|---:|---:|---:|
| 500 | 384 | 12.2–12.6 | 12.2–12.6 | 13.1–13.6 | 13.1–13.6 |
| 500 | 1024 | 18.8–20.8 | 18.9–20.9 | 18.5–19.4 | 18.6–19.4 |
| 5000 | 384 | 34.4–42.3 | 34.5–39.0 | 43.3–47.2 | 43.3–49.4 |
| 5000 | 1024 | 74.4–77.1 | 74.0–74.8 | 94.4–95.7 | 94.0–96.3 |

## Fit on a sample, transform more rows

Fit once on 500 rows outside the clock, then repeatedly transform 5,000 new
rows. Entries are median / p95 ms; RSS is the whole process peak.

| d | cap | Plain transform | White transform | Plain / white RSS MiB |
|---:|---:|---:|---:|---:|
| 384 | 10 | 5.076 / 5.234 | 5.670 / 5.752 | 28.4 / 28.4 |
| 384 | 30 | 5.144 / 5.482 | 6.873 / 6.981 | 29.0 / 29.0 |
| 384 | 50 | 5.421 / 5.557 | 8.002 / 8.176 | 29.7 / 29.7 |
| 1024 | 10 | 13.162 / 14.222 | 13.459 / 14.727 | 58.3 / 57.8 |
| 1024 | 30 | 13.377 / 14.276 | 14.552 / 15.080 | 57.3 / 57.9 |
| 1024 | 50 | 13.248 / 14.440 | 15.937 / 16.947 | 59.1 / 59.1 |

In this grid, whitening adds work proportional to the output size, while target
fitting costs about the same as fitting at its cap. Selecting six axes does not
avoid that initial capped factorization. Reusing a sample fit excludes fitting
from later projection calls; it does not establish how representative a sample
is for a particular corpus. The [contract](PCA_Options.md) and its named tests
cover numerical interpretation separately from these cost observations.
