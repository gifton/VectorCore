# VectorCore documentation

The references below describe the code in this checkout. For an installed
release, read the files at its tag and consult the [changelog](../CHANGELOG.md).
A feature on `main` is not necessarily in the latest published release.
For the current development pin and paused 0.4.0 release, start with [release status](../RELEASE_STATUS.md).
In particular, `v0.3.3` does not include the subsequent MemoryPool and Intel
macOS/Mac Catalyst FP16 fixes listed under [Unreleased](../CHANGELOG.md#unreleased).
The installation example's version requirement does not itself include
unreleased commits.

## Current references

| Document | Purpose |
|---|---|
| [Project README](../README.md) | Installation, a complete quick start, capabilities, and support limits |
| [API overview](API_Overview_Map.md) | Public entry points, provider bindings, and actual search/matrix routing |
| [Package boundaries](Package_Boundaries.md) | What Core owns and where the surrounding libraries fit |
| [Numerical behavior](Numerical_Behavior.md) | Score conventions, Top-K ordering, precision, and validation boundaries |
| [Memory alignment](Memory_Alignment.md) | Contiguity, allocation, borrowing, transfer, and caller obligations |
| [SIMDStorage migration](SIMDStorage_Migration.md) | The 0.4.0 by-value mutable-borrow requirement and conformer/caller changes |
| [SoA layout contract](SoA_Layout_Contract.md) | Frozen FP32 lane layout and logical versus allocated bytes |
| [Linear algebra and projection](Linear_Algebra_and_Projection.md) | Factorization shapes, PCA, KNNGraph, UMAP, and scale limits |
| [PCA options](PCA_Options.md) | Capped variance targets, optional whitening and numerical limits |
| [PCA observations](PCA_Options_Observations.md) | Release fit and projection costs on one host |
| [Roadmap](ROADMAP.md) | Current documentation priority and explicitly proposed future directions |
| [Contributing](../CONTRIBUTING.md) | Development, verification, performance evidence, and support policy |
| [Maintaining and forks](Maintaining.md) | Review, release, and repository-policy maintenance |
| [Review patterns](audits/REVIEW-PATTERNS.md) | Signs of gaps in numerical comparisons, policy checks and dated records |
| [Configured CI contracts](executed-ci-contracts.md) | Required commands, selected workloads, and execution limits |
| [UMAP reference checks](UMAP_Reference_Checks.md) | Mandatory paired exact checks, bit-for-bit same-runner CI comparisons, historical fixture budgets and reviewed environment re-capture |
| [UMAP starting positions](UMAP_Placement.md) | Stateless membership placement, two-sided graphs, exact matches and lifecycle |
| [Placement observations](UMAP_Placement_Observations.md) | Reproducible quality comparisons and Release costs on one host |
| [UMAP placement requirements](UMAP_Placement_Requirements.md) | Resolution of the requirements carried forward from fit cleanup |
| [Test environment controls](Test_Environment_Controls.md) | Tracked gate activation and child-selector ownership |
| [Benchmark measurement boundaries](Benchmark_Measurement_Boundaries.md) | Report identity, timed work, comparison rules, and provenance limits |
| [Security reporting](../SECURITY.md) / [Code of Conduct](../CODE_OF_CONDUCT.md) | Private reporting and community expectations |

The [source](../Sources/VectorCore/) defines exact signatures.
The [tests](../Tests/) exercise particular contracts; neither a green test run
nor a source comment proves a broader unsupported guarantee.

Complete Swift blocks in the README Quick Start and the refreshed API, memory,
SoA, and projection references are compiled and executed by
[`consumer_smoke.py`](../Scripts/ci/consumer_smoke.py). This checks public
consumer usage, not exhaustive numerical correctness or external GPU integration.

## Tutorials and guides

The [Performance Guide](Performance_Guide.md) and the
[nearest-neighbor how-to](HowTo_NearestNeighbor.md) were rewritten with the
stabilization program and are maintained pages: the claim ledger
(`Scripts/ci/check_claim_ledger.py`) covers their statements as it covers the
API overview. Their Swift blocks are fragments, not standalone programs, so
`consumer_smoke.py` does not compile them. The [Guides directory](../Guides/)
received small edits in the same program and is otherwise older material; where
a guide and a reference disagree, the references above and the
[source](../Sources/VectorCore/) are authoritative. For the benchmark CLI, see
the [contribution benchmark instructions](../CONTRIBUTING.md#performance-changes).

## Verification and measurements

Start with the [0.4.0 evidence index](release-evidence.md) for current policy,
qualification results and historical investigations. See
[evidence publication and recovery](evidence-storage.md) for portable paths,
archived records, and recovery of unchanged originals.

These are dated evidence, not rolling promises of support or performance:

- [0.4.0 remaining release gates, November 5, 2026](reviews/2026-11-05-release-gates/README.md) — compiler acceptance, platform coverage and host readiness
- [0.4.0 second-phase remediation, November 4, 2026](reviews/2026-11-04-release-phase-two/README.md) — iOS portability, broader sanitizer evidence, independent benchmark validation and remaining gates
- [0.4.0 first-phase remediation, November 4, 2026](reviews/2026-11-04-release-phase-one/README.md) — compiler investigation, Release sanitizer execution, comparator repairs and remaining gates
- [0.4.0 qualification, November 4, 2026](reviews/2026-11-04-release-qualification/README.md) — exact-source hosted results and remaining release limits
- [0.3.1 verification baseline](verification-baseline-0.3.1.md)
- [Top-K contract and 0.3.3 verification](verification-topk-nan-contract-2026-09-05.md)
- [Public-readiness acceptance, September 7, 2026](verification-public-readiness-2026-09-07.md)
- [Top-K benchmark procedure](../Benchmarks/TopKNaNContract/README.md)
  and [results](../Benchmarks/TopKNaNContract/RESULTS.md)
- [Benchmark baseline storage](../Benchmarks/baselines/README.md)

Each record's commit, hardware, toolchain, selected cases, skips, and stated
limitations bound its claims. Current jobs are defined in
[CI](../.github/workflows/ci.yml); inspect run results for the revision of
interest. A compile check is not a runtime device test.

## Historical designs and plans

Historical documents remain at their original paths to preserve source,
guide, and external links. Their APIs, dates, checklists, and architectural
assertions may be superseded. They are not installation instructions or an
active backlog.

- [Early Vector(N) evolution](Vector_N_evolution_1.md),
  [early future roadmap](future_roadmap.md), and
  [March 2026 implementation plan](vc_implementatino_plan_mar26.md)
- [Beta evolution 2](beta-evolution-2/): optimization, build, concurrency,
  API, benchmark, and C-kernel proposals
- [Beta evolution 3](beta-evolution-3/): design documents, master plan,
  and historical test triage
- [Beta evolution 4](beta-evolution-4/): matrix distance, quantization,
  provider/buffer interfaces, and sibling integration proposals
- [Semantic-search gap analysis](gap-analysis-hn-semantic-search.md)
  and [its implementation plan](gap-analysis-hn-semantic-search-PLAN.md)
- [Copied index kernel specifications](../VectorIndex/kernel-specs/README.md)
  (not a VectorIndex implementation in this package)
- [GitHub readiness review, September 6](GitHub_Readiness_Review_2026-09-06.md)
  and [hardening implementation plan](GitHub_Hardening_Implementation_Plan.md);
  read the later [acceptance record](verification-public-readiness-2026-09-07.md)
  for the verified follow-up
- [Documentation-refresh work plan](superpowers/plans/2026-09-08-documentation-refresh.md)

Use [Package Boundaries](Package_Boundaries.md) and the
[current roadmap](ROADMAP.md) when deciding what belongs in Core today.
