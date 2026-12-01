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
    /// Throws when the cap cannot reach the target; whitening uses the retained model's scales.
    public static func pca<V: VectorProtocol>(
        _ vectors: [V], varianceTarget: Float, maxComponents: Int,
        config: PCAConfig = PCAConfig(), whiten: Bool = false
    ) throws -> (projected: [[Float]], model: PCAModel) where V.Scalar == Float {
        let model = try PCAModel.fit(vectors, varianceTarget: varianceTarget,
                                     maxComponents: maxComponents, config: config)
        return (try model.transform(vectors, whiten: whiten), model)
    }
}
