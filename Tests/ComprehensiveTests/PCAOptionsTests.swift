import Testing
@testable import VectorCore

@Suite struct PCAOptionsTests {
    @Test(arguments: [false, true])
    func fixedCountOptionHonorsWhitening(_ whiten: Bool) throws {
        let result = try Operations.pca(PCAExtensionFixtures.diagonal, components: 3, whiten: whiten)
        #expect(result.model.componentCount == 3)
        let expected = whiten ? 1.0 : 128.0 / 7
        #expect(abs(PCAWhiteningOracle.variance(result.projected, component: 0) - expected) < 5e-4)
        let composed = try result.model.transform(PCAExtensionFixtures.diagonal, whiten: whiten)
        #expect(result.projected.map { $0.map(\.bitPattern) } == composed.map { $0.map(\.bitPattern) })
    }

    @Test(arguments: [false, true])
    func nondefaultFixedCountForwardsConfiguration(_ whiten: Bool) throws {
        let data = PCAExtensionFixtures.sample()
        let config = PCAConfig(oversampling: 2, powerIterations: 1, center: false, seed: 19)
        let fit = try PCAModel.fit(data, components: 4, config: config)
        let legacy = try Operations.pca(data, components: 4, config: config)
        let expected = whiten ? try fit.transform(data, whiten: true) : legacy.projected
        let result = try Operations.pca(data, components: 4, config: config, whiten: whiten)
        let defaults = try Operations.pca(data, components: 4, whiten: whiten)
        let words = expected.map { $0.map(\.bitPattern) }
        #expect(result.projected.map { $0.map(\.bitPattern) } == words)
        #expect(defaults.projected.map { $0.map(\.bitPattern) } != words)
        PCAExtensionFixtures.expectPrefix(result.model, of: fit, count: 4)
    }

    @Test(arguments: [false, true])
    func targetOptionSelectsAndScales(_ whiten: Bool) throws {
        let result = try Operations.pca(PCAExtensionFixtures.diagonal, varianceTarget: 0.9, maxComponents: 3, whiten: whiten)
        #expect(result.model.componentCount == 2)
        #expect(result.projected.allSatisfy { $0.count == 2 })
        let expected = whiten ? 1.0 : 128.0 / 7
        #expect(abs(PCAWhiteningOracle.variance(result.projected, component: 0) - expected) < 5e-4)
    }

    @Test(arguments: [false, true])
    func targetOperationPreservesUncenteredConfiguration(_ whiten: Bool) throws {
        let data = PCAExtensionFixtures.sample()
        let config = PCAConfig(oversampling: 2, powerIterations: 1, center: false, seed: 19)
        let expected = try PCAModel.fit(data, varianceTarget: 0.5, maxComponents: 5, config: config)
        let scores = try expected.transform(data, whiten: whiten)
        let actual = try Operations.pca(data, varianceTarget: 0.5, maxComponents: 5, config: config, whiten: whiten)
        #expect(expected.mean.allSatisfy { $0.isZero })
        PCAExtensionFixtures.expectPrefix(actual.model, of: expected, count: expected.componentCount)
        #expect(actual.projected.map { $0.map(\.bitPattern) } == scores.map { $0.map(\.bitPattern) })
    }

    @Test func oldFunctionReferencesAndDefaultWhiteningPreserveWords() throws {
        typealias Fit = ([DynamicVector], Int, PCAConfig) throws -> PCAModel
        typealias Project = ([DynamicVector], Int, PCAConfig) throws -> (projected: [[Float]], model: PCAModel)
        let fit: Fit = PCAModel.fit
        let project: Project = Operations.pca
        let data = PCAExtensionFixtures.diagonal
        let model = try fit(data, 3, .init())
        let inferredSingle = model.transform
        let single: ([Float]) throws -> [Float] = model.transform
        let batch: ([DynamicVector]) throws -> [[Float]] = model.transform
        #expect(try single(data[0].toArray()).map(\.bitPattern) == model.transform(data[0].toArray(), whiten: false).map(\.bitPattern))
        #expect(try inferredSingle(data[0].toArray()).map(\.bitPattern) == single(data[0].toArray()).map(\.bitPattern))
        let old = try project(data, 3, .init())
        let explicit = try Operations.pca(data, components: 3, whiten: false)
        #expect(old.projected.map { $0.map(\.bitPattern) } == explicit.projected.map { $0.map(\.bitPattern) })
        #expect(try batch(data).map { $0.map(\.bitPattern) } == explicit.projected.map { $0.map(\.bitPattern) })
        let implicit = try Operations.pca(data, varianceTarget: 0.9, maxComponents: 3)
        let plain = try Operations.pca(data, varianceTarget: 0.9, maxComponents: 3, whiten: false)
        #expect(implicit.projected.map { $0.map(\.bitPattern) } == plain.projected.map { $0.map(\.bitPattern) })
        #expect(abs(PCAWhiteningOracle.variance(implicit.projected, component: 0) - 128.0 / 7) < 5e-4)
    }

    @Test func targetFailuresArePropagated() throws {
        for target: Float in [-1, 0.99] {
            let error = try PCAExtensionFixtures.error {
                _ = try Operations.pca(PCAExtensionFixtures.diagonal, varianceTarget: target, maxComponents: 1, whiten: true)
            }
            #expect(error.kind == (target < 0 ? .invalidData : .operationFailed))
            #expect(error.context.additionalInfo["varianceTarget"] != nil)
            if target > 0 { #expect(error.context.additionalInfo["reason"] == "varianceTargetNotReached") }
        }
    }

    @Test(arguments: [false, true])
    func oneShotFitsOnceAndRepeatsExactly(_ whiten: Bool) throws {
        let data = PCAExtensionFixtures.sample()
        let config = PCAConfig(oversampling: 2, seed: 19)
        let calls = PCAFactorizationCalls()
        let provider = PCARecordingProvider(base: Operations.linearAlgebraProvider, calls: calls)
        let first = try Operations.$linearAlgebraProvider.withValue(provider) {
            try Operations.pca(data, varianceTarget: 0.5, maxComponents: 5, config: config, whiten: whiten)
        }
        #expect(calls.snapshot().svdRows == [7])
        #expect(calls.snapshot().qrCount == 5)
        let second = try Operations.pca(data, varianceTarget: 0.5, maxComponents: 5, config: config, whiten: whiten)
        #expect(first.projected.map { $0.map(\.bitPattern) } == second.projected.map { $0.map(\.bitPattern) })
        PCAExtensionFixtures.expectPrefix(first.model, of: second.model, count: 1)
    }
}
