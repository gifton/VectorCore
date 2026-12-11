extension Operations {
    /// Fits a fixed number of components and optionally whitens their projections.
    /// See `PCAModel.transform(_:whiten:)` for scaling and range-error behavior.
    public static func pca<V: VectorProtocol>(
        _ vectors: [V], components: Int, config: PCAConfig = PCAConfig(), whiten: Bool
    ) throws -> (projected: [[Float]], model: PCAModel) where V.Scalar == Float {
        if !whiten { return try pca(vectors, components: components, config: config) }
        let model = try PCAModel.fit(vectors, components: components, config: config)
        return (try model.transform(vectors, whiten: true), model)
    }

    /// Fits once at `maxComponents`, retaining the first prefix that reaches the target.
    /// Whitening uses the retained model's scales. PCAOptionsTests.oneShotFitsOnceAndRepeatsExactly
    /// and targetOptionSelectsAndScales exercise both outputs. targetFailuresArePropagated
    /// covers a cap that cannot reach the target.
    public static func pca<V: VectorProtocol>(
        _ vectors: [V], varianceTarget: Float, maxComponents: Int,
        config: PCAConfig = PCAConfig(), whiten: Bool = false
    ) throws -> (projected: [[Float]], model: PCAModel) where V.Scalar == Float {
        let model = try PCAModel.fit(vectors, varianceTarget: varianceTarget,
                                     maxComponents: maxComponents, config: config)
        return (try model.transform(vectors, whiten: whiten), model)
    }
}
