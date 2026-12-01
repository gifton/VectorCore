import Foundation
import VectorCore

let arguments = Array(CommandLine.arguments.dropFirst())
precondition(arguments.count == 5)
let rows = Int(arguments[0])!
let dimension = Int(arguments[1])!
let cap = Int(arguments[2])!
let mode = arguments[3]
let fitRows = Int(arguments[4])!
precondition(rows >= 2 && fitRows >= 2 && dimension > cap && cap > 0)
precondition(["fixed", "target", "plain", "white"].contains(mode))
let config = PCAConfig(seed: 67)
func fixture(_ count: Int, seed: UInt64) -> [DynamicVector] {
    var state = seed
    return (0..<count).map { _ in
        DynamicVector((0..<dimension).map { column -> Float in
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int(state >> 40) - 8388608) / 8388608 / Float(column + 1)
        })
    }
}
let training = fixture(fitRows, seed: 93)
let isTransform = mode == "plain" || mode == "white"
let vectors = isTransform ? fixture(rows, seed: 119) : []
var fingerprint: UInt64 = 14695981039346656037
@MainActor @inline(never) func consume(_ values: [Float]) {
    for value in values {
        precondition(value.isFinite)
        fingerprint = (fingerprint ^ UInt64(value.bitPattern)) &* 1099511628211
    }
}
@MainActor @inline(never) func consume(_ model: PCAModel) {
    consume(model.components)
    consume(model.explainedVariance)
    consume(model.explainedVarianceRatio)
    for value in model.mean {
        precondition(value.isFinite)
        fingerprint = (fingerprint ^ value.bitPattern) &* 1099511628211
    }
}
let reusable: PCAModel? = isTransform
    ? try PCAModel.fit(training, components: cap, config: config) : nil
var selected = cap
@MainActor func measure() throws -> Double {
    let start = DispatchTime.now().uptimeNanoseconds
    if let model = reusable {
        let projected = try model.transform(vectors, whiten: mode == "white")
        let end = DispatchTime.now().uptimeNanoseconds
        precondition(projected.count == rows && projected.allSatisfy { $0.count == cap })
        for row in projected { consume(row) }
        return Double(end - start) / 1_000_000
    }
    let model = mode == "fixed"
        ? try PCAModel.fit(training, components: cap, config: config)
        : try PCAModel.fit(training, varianceTarget: 0.9, maxComponents: cap, config: config)
    let end = DispatchTime.now().uptimeNanoseconds
    selected = model.componentCount
    consume(model)
    return Double(end - start) / 1_000_000
}
let thermalBefore = ProcessInfo.processInfo.thermalState.rawValue
let lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
_ = try measure()
var milliseconds: [Double] = []
for _ in 0..<7 { milliseconds.append(try measure()) }
let result: [String: Any] = ["rows": rows, "dimensions": dimension, "cap": cap,
    "fitRows": fitRows, "mode": mode, "selected": selected, "milliseconds": milliseconds,
    "fingerprint": String(fingerprint), "thermalBefore": thermalBefore,
    "thermalAfter": ProcessInfo.processInfo.thermalState.rawValue, "lowPowerMode": lowPower,
    "configuration": VectorCoreCompiledFeatures.configuration,
    "warmups": 1, "samples": 7, "seed": 67, "varianceTarget": 0.9]
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]))
