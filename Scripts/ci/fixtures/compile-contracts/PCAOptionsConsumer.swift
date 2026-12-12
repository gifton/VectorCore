import Foundation
import VectorCore

typealias FixedFit = ([DynamicVector], Int, PCAConfig) throws -> PCAModel
typealias TargetFit = ([DynamicVector], Float, Int, PCAConfig) throws -> PCAModel
typealias Result = (projected: [[Float]], model: PCAModel)
let legacyFit: FixedFit = PCAModel.fit
let targetFit: TargetFit = PCAModel.fit
let legacyOperation: ([DynamicVector], Int, PCAConfig) throws -> Result = Operations.pca
let fixedOperation: ([DynamicVector], Int, PCAConfig, Bool) throws -> Result = Operations.pca
let targetOperation: ([DynamicVector], Float, Int, PCAConfig, Bool) throws -> Result = Operations.pca
let rows: [[Float]] = [[1, 0], [-1, 0], [0, 2], [0, -2]]
let data = rows.map { DynamicVector($0) }
let config = PCAConfig(seed: 17)
let full = try legacyFit(data, 2, config)
let model = try targetFit(data, 0.75, 2, config)
precondition(model.componentCount == 1)
precondition(model.components.map(\.bitPattern) == full.components.prefix(2).map(\.bitPattern))
let inferredSingle = model.transform
let single: ([Float]) throws -> [Float] = model.transform
let batch: ([DynamicVector]) throws -> [[Float]] = model.transform
let scaledSingle: ([Float], Bool) throws -> [Float] = model.transform
let scaledBatch: ([DynamicVector], Bool) throws -> [[Float]] = model.transform
let legacyQuery = try single([0, 4])
let inferredQuery = try inferredSingle([0, 4])
precondition(inferredQuery.map(\.bitPattern) == legacyQuery.map(\.bitPattern))
let plainQuery = try scaledSingle([0, 4], false)
precondition(legacyQuery.map(\.bitPattern) == plainQuery.map(\.bitPattern))
let query = try scaledSingle([0, 4], true)
precondition(abs(Double(query[0]) - sqrt(6)) < 5e-4)
let scores = try scaledBatch(data, true)
let energy = scores.reduce(0.0) { $0 + Double($1[0]) * Double($1[0]) } / 3
precondition(abs(energy - 1) < 5e-4)
let raw = try batch(data)
let old = try legacyOperation(data, 2, config)
let unchanged = try fixedOperation(data, 2, config, false)
precondition(old.projected.map { $0.map(\.bitPattern) } == unchanged.projected.map { $0.map(\.bitPattern) })
let fixedWhite = try fixedOperation(data, 2, config, true)
for result in [unchanged, fixedWhite] {
    precondition(result.projected.count == data.count && result.projected.allSatisfy { $0.count == 2 })
}
let expectedWhite = try full.transform(data, whiten: true)
precondition(fixedWhite.projected.map { $0.map(\.bitPattern) } == expectedWhite.map { $0.map(\.bitPattern) })
let targetWhite = try targetOperation(data, 0.75, 2, config, true)
precondition(targetWhite.projected.map { $0.map(\.bitPattern) } == scores.map { $0.map(\.bitPattern) })
func sameModel(_ a: PCAModel, _ b: PCAModel) -> Bool {
    a.inputDimension == b.inputDimension && a.componentCount == b.componentCount
        && a.mean.map(\.bitPattern) == b.mean.map(\.bitPattern)
        && a.components.map(\.bitPattern) == b.components.map(\.bitPattern)
        && a.explainedVariance.map(\.bitPattern) == b.explainedVariance.map(\.bitPattern)
        && a.explainedVarianceRatio.map(\.bitPattern) == b.explainedVarianceRatio.map(\.bitPattern)
}
precondition(sameModel(fixedWhite.model, full) && sameModel(unchanged.model, full))
precondition(sameModel(targetWhite.model, model))
let defaultPlain = try Operations.pca(data, varianceTarget: 0.75, maxComponents: 2, config: config)
precondition(defaultPlain.projected.map { $0.map(\.bitPattern) } == raw.map { $0.map(\.bitPattern) })
do {
    _ = try Operations.pca(data, varianceTarget: 0.99, maxComponents: 1, whiten: true)
    preconditionFailure("expected capped target miss")
} catch let error as VectorError {
    precondition(error.kind == .operationFailed)
    precondition(error.context.additionalInfo["reason"] == "varianceTargetNotReached")
    for key in ["varianceTarget", "cumulativeRatio", "maxComponents", "totalVariance"] {
        precondition(error.context.additionalInfo[key] != nil)
    }
}
var state: UInt64 = 93
let wide = (0..<64).map { _ in
    DynamicVector((0..<1024).map { column -> Float in
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Int(state >> 40) - 8388608) / 8388608 / Float(column + 1)
    })
}
let native = try Operations.pca(wide, components: 10, whiten: true)
let nativeFit = try PCAModel.fit(wide, components: 10)
precondition(native.model.inputDimension == 1024 && native.model.componentCount == 10)
precondition(sameModel(native.model, nativeFit))
precondition(native.projected.count == 64)
precondition(native.projected.allSatisfy { $0.count == 10 && $0.allSatisfy { $0.isFinite } })
for column in 0..<10 {
    let values = native.projected.map { Double($0[column]) }
    let mean = values.reduce(0, +) / Double(values.count)
    let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(values.count - 1)
    precondition(abs(variance - 1) <= 1e-2, "component \(column) has sample variance \(variance)")
}
print("PCA_OPTIONS_OK")
