# Requirements carried forward to UMAP placement

Item 3.5 is implemented by `Operations.umapPlacementStart` and the separate
`BipartiteKNNGraph`. The binding public behavior is documented in
[UMAP starting positions](UMAP_Placement.md); measured observations are in
[placement observations](UMAP_Placement_Observations.md).

The accepted requirements are resolved as follows:

- Compare original finite Float values exactly, with vector signed zeros equal.
  Choose the lowest matching reference index globally and copy coordinate words,
  including signed zeros. This overrides a supplied graph that omits that match.
- Nonmatching supplied rows retain their indices, distances and degree. Reuse
  `KNNGraph.Metric`. Its two cases, `.euclidean` and `.cosine`, are closed through
  0.4.x. Cosine rejects all zero vectors before matching on both routes.
- Validate the entire call before output or callbacks, including unused references.
- Use the minimum distance in the row, including zero, as rho. Keep arithmetic
  per query and the bandwidth floor local to the row. The variant
  is named rowLocalMembershipV1; cross-platform/toolchain bit identity is not promised.
- Check cancellation on entry before validation, between row blocks, and around
  every synchronous callback including completion, even without a handler.
- Use the separate `UMAPPlacementProgress` type with preparation, graph and placement
  stages. Later releases may add placement stages, so client switches need a
  `default` case. Zero queries validate and emit no events. `UMAPProgress.Stage`
  stays closed at four fit stages through 0.4.x.
- Preserve existing fit arithmetic, graph distances, RNG and defaults. Placement
  initializes coordinates only; future refinement has a separate contract.

The executable evidence is linked from the contract. This note records the
resolution of requirements carried through the preceding fit-progress cleanup.
