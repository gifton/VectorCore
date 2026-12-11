# VectorCore

[![Swift](https://img.shields.io/badge/Swift-6.0-orange.svg?style=flat)](https://swift.org)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%2014%2B%20|%20iOS%2018%2B%20|%20tvOS%2017%2B%20|%20visionOS%201%2B-blue.svg?style=flat)](https://swift.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)
[![SPM](https://img.shields.io/badge/SPM-compatible-brightgreen.svg?style=flat)](https://swift.org/package-manager/)
[![CI](https://github.com/gifton/VectorCore/actions/workflows/ci.yml/badge.svg)](https://github.com/gifton/VectorCore/actions/workflows/ci.yml)

VectorCore provides CPU vector math for Swift on Apple platforms, with generic
fixed dimensions, specialized SIMD vector types, distance metrics, batch
search, and projection primitives (PCA and UMAP). It has no third-party package
dependencies; its implementation uses Swift, a `VectorCoreC` target, and Apple's
Accelerate framework.

Use it for the numerical work underneath semantic search, clustering, and
on-device analysis. It does not generate embeddings or maintain a persistent
vector index. See [Package Boundaries](Docs/Package_Boundaries.md) for its role
alongside VectorIndex, VectorAccelerate, EmbedKit, and SwiftTopics.

## Installation

While 0.4.0 release preparation is paused, use the development pin and compiler
and platform guidance in [release status](RELEASE_STATUS.md).

The example below allows releases from `0.3.3` up to, but excluding, `1.0.0`.
This includes `0.4.0` when that release is available. Clients moving to 0.4 should
also read the [`SIMDStorage` migration guide](Docs/SIMDStorage_Migration.md).

Add VectorCore to your Swift Package Manager dependencies:

```swift
dependencies: [
    .package(url: "https://github.com/gifton/VectorCore.git", from: "0.3.3")
]
```

Then add it to your target:

```swift
.target(
    name: "YourTarget",
    dependencies: ["VectorCore"]
)
```

If this dependency resolves to `0.3.3`, it does **not** include the later
MemoryPool lifetime/bookkeeping fixes or the Intel macOS/Mac Catalyst FP16
compile fixes described in this checkout. See [Unreleased changes](CHANGELOG.md#unreleased)
before relying on those fixes; consult documentation at the resolved tag for
a released dependency's behavior. The stable installation example does not select
the alpha preview.

## Quick Start

This complete program can be used as an executable target's `main.swift`:

```swift
import VectorCore

let first = Vector512Optimized(repeating: 1.0)
let second = Vector512Optimized(repeating: 2.0)

let dot: Float = first.dotProduct(second)
let distance: Float = first.euclideanDistance(to: second)
let unit = try first.normalized().get()

// Generic vectors encode their dimension in the type.
let embedding = Vector<Dim768>(repeating: 0.5)

print("Dot product: \(dot), distance: \(distance)")
print("Unit magnitude: \(unit.magnitude), embedding magnitude: \(embedding.magnitude)")

// Search a supplied collection. Results refer to its original indices.
let neighbors = try await Operations.findNearest(
    to: first, in: [second, first], k: 1, metric: EuclideanDistance())
precondition(neighbors.count == 1 && neighbors[0].index == 1)
print("Nearest candidate: \(neighbors[0].index)")
```

This example is compiled and executed as a separate downstream package by
the [documentation consumer check](Scripts/ci/consumer_smoke.py).

## API and performance

- `Vector<D>` encodes fixed dimensions in its type; `DynamicVector` accepts
  runtime dimensions. Runtime input and buffer validation still matter.
- `Vector384Optimized`, `Vector512Optimized`, `Vector768Optimized`, and `Vector1536Optimized` provide
  specialized SIMD storage and kernels for common embedding dimensions.
- `Operations`, `BatchOperations`, and `MatrixDistance` expose vector, batch,
  and query-by-candidate matrix operations. Routing depends on operation,
  input size, configuration, and provider availability.
- Built-in metrics include Euclidean, cosine, Manhattan, Chebyshev, Hamming,
  Minkowski, and dot-product distance.
- `PCAModel` supports fitting and reusing a linear projection.
  `Operations.umap` produces a nonlinear layout from vectors or a supplied
  `KNNGraph`. See [Linear Algebra and Projection](Docs/Linear_Algebra_and_Projection.md)
  for scope and scale limits.
- Provider overrides use `@TaskLocal`; see the
  [API overview](Docs/API_Overview_Map.md) for the public surface.

Allocation behavior depends on the type and operation. Generic
[`DimensionStorage`](Sources/VectorCore/Storage/DimensionStorage.swift) defaults
to managed heap storage above 16 elements. Results, copies, and batch scratch
storage may allocate. There is no package-wide allocation-free guarantee.

Measure performance in Release on your workload. The
[Top-K benchmark record](Benchmarks/TopKNaNContract/RESULTS.md) gives a specific
before/after comparison with hardware, samples, and limitations; it does not
measure allocations or establish a universal speedup. See
[contribution benchmark instructions](CONTRIBUTING.md#performance-changes).

## Numerical behavior and unsafe buffers

Floating-point operations can overflow, propagate non-finite values, and produce
slightly different results across kernels. Validation and error behavior are
API-specific: check the selected API's contract when handling zero norms,
NaNs, infinities, or untrusted dimensions. A throwing initializer or checked
operation does not imply that every subsequent operation validates its inputs.

`TopKSelection` orders numeric scores, including infinities, before NaNs.
Its default tie policy prefers smaller original indices; exact ties include
signed zeros and pairs of NaNs. For positive `k`, selection retains NaNs when
needed to return `min(k, count)` candidates. These contracts are exercised by
[TopKNaNContractTests](Tests/ComprehensiveTests/TopKNaNContractTests.swift).
Metric computation can round differently before selection; this ordering rule
does not promise identical results for different computed scores.
See [Numerical Behavior](Docs/Numerical_Behavior.md) for score conventions,
matrix precision tradeoffs, and API-specific non-finite handling.

For unsafe APIs, callers must provide valid counts, initialized elements,
required alignment, and sufficient storage; respect aliasing and exclusivity
rules. Pointers borrowed by a closure must not escape that closure. Keep owned
allocations alive until all consumers finish, and coordinate mutation and
ownership transfer across tasks. See
[Memory Alignment](Docs/Memory_Alignment.md) and
[UnifiedVectorBuffer](Sources/VectorCore/Storage/UnifiedVectorBuffer.swift).

The package enables Swift 6 strict concurrency checking, but some buffer and
pool types use `@unchecked Sendable`, which relies on manually maintained
invariants. `MemoryPool` is a class with explicit synchronization. Neither
conformance nor compiler checking makes arbitrary shared pointer mutation safe.

## GPU integration

VectorCore contains CPU implementations and buffer/provider interfaces for
integration with the separate VectorAccelerate package. `UnifiedVectorBuffer`
provides a scoped contiguous read view; it does **not** imply page alignment.
`PageAlignedBuffer` and opt-in page-aligned SoA storage provide additional
allocation contracts. GPU import, ownership, and synchronization require the
consumer to follow those contracts. See
[Package Boundaries](Docs/Package_Boundaries.md) and
[SoA Layout Contract](Docs/SoA_Layout_Contract.md).

## Requirements and compatibility

The manifest requires Swift tools 6.0 and declares these minimum deployment
targets: macOS 14, iOS 18, tvOS 17, and visionOS 1. watchOS is not supported.

The [0.4.0 platform coverage decision](Docs/reviews/2026-11-17-platform-coverage/decision.md)
prioritizes Apple silicon macOS and iOS. It requires an iOS 18 simulator run,
current-runtime simulator checks and a physical-iPhone/iPad Release consumer.
Intel, minimum-macOS, tvOS, visionOS and additional Catalyst runtime qualification
are deferred; their existing compilation checks remain required. visionOS is a
future runtime target. These coverage limits do not certify untested combinations.

For the selected 0.4.0 candidate, read the [Xcode 27.2 build 27B52 support
restrictions](Docs/reviews/2026-11-10-compiler-acceptance/decision.md). This compiler can
silently produce wrong values for valid Swift descriptor-inout compositions.
Additional inout handoffs of borrowed buffer descriptors/views or pointer-bearing
wrappers remain excluded, transitively through helper and conformer chains.
The restriction is not a complete proof against miscompilation. See the
[current release status](RELEASE_STATUS.md) for assessed routes/runtimes and the
remaining admission gates; the selected candidate is not a published stable release.

Deployment targets are distinct from tested configurations. The
[November 4 qualification record](Docs/reviews/2026-11-04-release-qualification/README.md)
records full hosted Debug/Release suites with Xcode 16.2 and 26.3, selected
sanitizer workloads, Apple platform compilation and the remaining runtime limits.
It also records compiler-specific Release numerical failures; a green CI
aggregate does not resolve those failures. The
[hosted execution record](Docs/reviews/2026-11-04-release-qualification/hosted-ci.md)
identifies the exact tested commit and compiler versions. Simulator compilation
does not establish runtime behavior on devices. Linux is not a supported or
tested platform for this package.

`VectorCoreBenchmarking` and `vectorcore-bench` are macOS host tooling, not part of
the library's platform support; see
[Package Boundaries](Docs/Package_Boundaries.md#products-and-hosts).

VectorCore is pre-1.0. Minor releases may change APIs or numerical behavior;
patch releases aim to preserve source compatibility but may correct documented
bugs. Read release notes and test updates against your workload. See
[Contributing](CONTRIBUTING.md#compatibility-and-support) for support policy.

## Documentation and contributing

Start with the [documentation index](Docs/README.md), which separates current
references, dated verification evidence, historical plans, and tutorials
awaiting a separate guide refresh. Documentation describes its checkout;
for a pinned release, read the docs at that tag and its [release notes](CHANGELOG.md).

- [API Overview](Docs/API_Overview_Map.md)
- [Package Boundaries](Docs/Package_Boundaries.md)
- [Numerical Behavior](Docs/Numerical_Behavior.md)
- [Memory Alignment](Docs/Memory_Alignment.md)
- [SoA Layout Contract](Docs/SoA_Layout_Contract.md)
- [Linear Algebra and Projection](Docs/Linear_Algebra_and_Projection.md)
- [Roadmap](Docs/ROADMAP.md)
- [Contributing](CONTRIBUTING.md)
- [Security reporting](SECURITY.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Maintainer and fork guidance](Docs/Maintaining.md)

## License

VectorCore is released under the MIT License. See [LICENSE](LICENSE) for details.
