# Placement observations — 30 November 2026

These observations describe the initial [rowLocalMembershipV1](UMAP_Placement.md)
implementation on one host. They are not a performance gate, Python parity claim,
or proof of quality on a consumer's learned map. Exact-copy, graph-authority,
finite/error, batch and lifecycle behavior is tested separately.

## Reproduction and provenance

[`observe_umap_placement.py`](../Scripts/validation/observe_umap_placement.py)
builds [`UMAPPlacementProbe.swift`](../Scripts/validation/UMAPPlacementProbe.swift)
as an external Release consumer with ordinary `import VectorCore`. It records
inputs, input hashes, raw outputs and words, timings, binary hash and host metadata.
The numerical implementation lives only in the library. Output directories must
be new; set `PLACEMENT_EVIDENCE_ROOT` to an external evidence directory or an
ignored directory before running these commands.

```sh
python3 Scripts/validation/observe_umap_placement.py \
  --mode words --output "${PLACEMENT_EVIDENCE_ROOT}/words"
python3 Scripts/validation/observe_umap_placement.py \
  --mode performance --output "${PLACEMENT_EVIDENCE_ROOT}/performance"
# Quality mode needs NumPy, SciPy and Numba in the invoking Python environment.
python3 Scripts/validation/observe_umap_placement.py \
  --mode quality --output "${PLACEMENT_EVIDENCE_ROOT}/quality" \
  --upstream /path/to/reviewed/umap_.py
```

The original observation consumer was built from `0c81986` plus the new probe
files; production sources were already committed and unchanged during measurement.
Binary SHA256: `2c38e6cf3090826c50e64433811e878d8380bffbdce1c5155986d6093ea9cafb`.
`--binary /path/to/Probe` reuses an existing executable and records its hash.

Host: Mac15,9, Apple M3 Max, macOS 27.0.1, arm64. Compiler: Xcode 27.2 (27B52),
Swift 6.4.2 (`swiftlang-6.4.2.1.9`, driver 1.168.6). AC power, battery full.
The quality environment used Python 3.14.1, NumPy 2.5.5, SciPy 1.18.1 and
Numba 0.68.1. These are observation-tool dependencies only.

## Quality on fixed analytic maps

The harness freezes three deterministic fixtures before comparing methods:

- **Warped grid:** 289 references and 64 offset held-out queries, mapped from
  `(x,y)` to four-dimensional `[x,y,0.4xy,0.3(x²-y²)]`; reference/target map
  coordinates are `(x,y)`. Euclidean distance.
- **Helix:** 161 references and 64 held-out parameters, with vectors
  `[cos(t),sin(t),0.12t,0.15cos(2t)]` and map coordinates `[t,0.25sin(2t)]`.
  Euclidean distance.
- **Ties and duplicates:** eight references and eight queries under cosine,
  retaining scalar multiples, exact duplicates with different map coordinates,
  original-vector exact matches and angular ties. Targets are explicit illustrative
  choices in the fixture, not learned ground truth. In particular, duplicate
  vectors with incompatible coordinates do not define a unique interpolation.

All methods use the same reference coordinates, eight reference neighbors per
query and the same library-built neighbor indices/distances. Inverse distance uses
`1/(d+0.001)` normalized over the row. The upstream comparison executes the exact
attached `umap-learn-0.6.0` functions `smooth_knn_dist`,
`compute_membership_strengths` and `init_graph_transform`, including their original
Numba decorators. The harness verifies source SHA256
`1441f803cf35a3412172c9d598f3ed6309e21dcfc4e416e4e677163faf05af88`
before compiling their AST bodies. It supplies Float32 distances, transform's
adjusted local connectivity zero, bipartite memberships and CSR zero elimination.
It runs the initializer before optimization/pruning. It does not run an upstream
neighbor search, learned fit or complete transform. This is execution of the
reviewed source, not a reimplementation labeled as upstream. See the
[upstream initializer reference](https://umap-learn.readthedocs.io/en/latest/_modules/umap/umap_.html#init_graph_transform)
for its public context; the hash, rather than that moving page, pins this experiment.

Error is Euclidean distance from the held-out two-dimensional target. Label
agreement is the fraction of the five nearest reference map coordinates with the
query target's quadrant label, averaged across queries; ties use reference order.
This simple geometric label measures one local property and is not semantic
clustering quality. Median and p95 are across queries, not repeated timings.

| Fixture | Method | Median error | p95 error | Five-neighbor label agreement |
|---|---|---:|---:|---:|
| Warped grid | rowLocalMembershipV1 | 0.018776 | 0.028224 | 87.8125% |
| Warped grid | Inverse distance | 0.041999 | 0.070754 | 87.8125% |
| Warped grid | Upstream initializer | 0.044587 | 0.075591 | 87.8125% |
| Helix | rowLocalMembershipV1 | 0.001788 | 0.003988 | 97.1875% |
| Helix | Inverse distance | 0.001001 | 0.001454 | 97.1875% |
| Helix | Upstream initializer | 0.003875 | 0.006725 | 97.1875% |
| Ties/duplicates | rowLocalMembershipV1 | 1.227316 | 2.591716 | 77.5% |
| Ties/duplicates | Inverse distance | 0.480725 | 3.287657 | 80% |
| Ties/duplicates | Upstream initializer | 1.563025 | 3.715379 | 75% |

The new method does not dominate inverse distance. It has lower error on the grid;
on the helix, inverse distance wins on 54 of 64 queries. Inspecting the adverse
helix rows found symmetric small interpolation biases: at target
`[2.662699,-0.204480]`, placement returns `[2.666079,-0.202260]`, versus inverse
distance `[2.663411,-0.203695]`. The formula intentionally uses a different weight
profile. This result is retained without tuning the fixture or calibration.

The tie stress exposes a larger deliberate difference. For query `[3,0]`, three
zero-distance references and the first positive-distance neighbor have zero
delta under the specified rho. Their four unit memberships produce `[3.5,0.5]`.
Inverse distance is about `[3.992420,0.004921]`; upstream's membership-one rule
copies `[0,0]`. Only an original-vector exact match invokes Core's copy rule.
The behavior is explained by the contract, but consumers should assess its visual
quality on their maps; this small experiment does not establish universal superiority.

Input SHA256 identities:

| Fixture | SHA256 |
|---|---|
| Warped grid | `767b1b15c67e6b6ece4af5e7bbef13edb7b0b01e1cc0770520ccf8a2e19a2962` |
| Helix | `de82701e18fe64097ecb2dc7818ba82cec893c1c175d9933b26210eda27b5f9f` |
| Ties/duplicates | `239c574b2cd48f62227bd6ff41b4c43083a7ba692be12be9c3791b94c38a7926` |

Each fixture also ran in three fresh consumer processes. Coordinate words,
supplied-route words, neighbor indices, offsets and Double distance words matched
across the three runs. This supplements the Debug/Release batch tests; it does not
extend their platform/toolchain scope.

## Release costs

Performance measurements are recorded separately for built and supplied graphs.
Each fresh process performs two warm-up calls and seven timed complete placement
calls. Timing includes validation, original-vector packing, per-call exact-match
index, calibration and output allocation; built calls also include normalization
and exhaustive neighbor construction. Parsing fixture JSON, converting it into
caller-owned vectors, and producing a supplied graph are outside the timed call.
The reference set and graph are reused; placement itself has no persistent cache.

The p95 uses nearest rank, so seven samples make it the largest observed sample.
It is a descriptive tail, not a stable latency estimate. Process peak RSS comes
from `/usr/bin/time -l` and includes JSON parsing, input storage, graph preparation,
warm-up and all samples; it is not a measurement of library-only live memory,
allocation count or allocation traffic. Units are bytes per this host's current
`getrusage(2)` manual; Apple's [time implementation](https://github.com/apple-oss-distributions/shell_cmds/blob/main/time/time.c)
prints `ru_maxrss` unchanged. Table values convert to MiB.

| Q | R | D | Metric | Built median / p95 ms | Supplied median / p95 ms | Peak RSS MiB, built / supplied |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 512 | 64 | euclidean | 0.247 / 0.266 | 0.156 / 0.177 | 9.7 / 9.7 |
| 1 | 512 | 64 | cosine | 0.363 / 0.394 | 0.172 / 0.184 | 9.7 / 9.7 |
| 1 | 512 | 768 | euclidean | 2.411 / 2.595 | 1.014 / 1.111 | 33.8 / 33.7 |
| 1 | 512 | 768 | cosine | 3.510 / 3.722 | 1.010 / 1.045 | 33.8 / 33.7 |
| 1 | 5000 | 64 | euclidean | 2.509 / 2.624 | 1.596 / 1.655 | 37.7 / 37.7 |
| 1 | 5000 | 64 | cosine | 3.423 / 3.669 | 1.569 / 1.588 | 37.7 / 37.7 |
| 1 | 5000 | 768 | euclidean | 23.094 / 23.673 | 10.208 / 10.322 | 351.3 / 351.3 |
| 1 | 5000 | 768 | cosine | 34.467 / 34.703 | 10.081 / 10.871 | 351.4 / 351.4 |
| 32 | 512 | 64 | euclidean | 2.245 / 2.297 | 0.274 / 0.288 | 10.1 / 10.0 |
| 32 | 512 | 64 | cosine | 2.365 / 2.475 | 0.249 / 0.259 | 10.0 / 10.0 |
| 32 | 512 | 768 | euclidean | 35.054 / 35.538 | 1.153 / 1.195 | 35.5 / 35.4 |
| 32 | 512 | 768 | cosine | 36.460 / 37.148 | 1.159 / 1.235 | 35.5 / 35.4 |
| 32 | 5000 | 64 | euclidean | 19.915 / 20.074 | 1.702 / 1.729 | 38.1 / 38.0 |
| 32 | 5000 | 64 | cosine | 19.614 / 19.807 | 1.671 / 1.717 | 38.2 / 38.1 |
| 32 | 5000 | 768 | euclidean | 340.975 / 362.051 | 10.318 / 10.502 | 353.5 / 353.5 |
| 32 | 5000 | 768 | cosine | 351.093 / 363.481 | 10.628 / 11.442 | 353.5 / 353.5 |
| 257 | 128 | 64 | euclidean | 6.091 / 6.411 | 0.756 / 0.816 | 10.1 / 9.5 |
| 257 | 128 | 64 | cosine | 5.934 / 6.077 | 0.737 / 0.742 | 9.5 / 9.5 |

All 36 route/metric/shape processes reported nominal thermal state before and
after measurement; `pmset` reported no thermal or performance warning. The
compiler, consumer-smoke and test runs had finished before these timings. Other
ordinary desktop activity was not controlled. Seven samples on one host do not
establish a throughput budget or latency guarantee.

The largest measured batch (Q=32, R=5,000, D=768) costs about 341–351 ms when
building neighbors and 10–11 ms with a supplied graph, with full per-call setup
included. The supplied route still pays to validate and index all references;
a single query against that reference set also costs about 10 ms. These results
support using caller-owned ANN graphs for larger reference sets. They do not
measure the cost or quality of producing an ANN graph.
