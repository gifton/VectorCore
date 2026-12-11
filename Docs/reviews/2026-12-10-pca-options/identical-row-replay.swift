import Foundation
import VectorCore

struct ScalarRow: VectorProtocol {
    typealias Scalar = Float
    var storage: Float
    var scalarCount: Int { 1 }
    init() { storage = 0 }
    init(repeating value: Float) { storage = value }
    init(_ array: [Float]) throws {
        guard array.count == 1 else { throw VectorError.dimensionMismatch(expected: 1, actual: array.count) }
        storage = array[0]
    }
    func toArray() -> [Float] { [storage] }
    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        try withUnsafePointer(to: storage) { try body(UnsafeBufferPointer(start: $0, count: 1)) }
    }
    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Float>) throws -> R) rethrows -> R {
        try withUnsafeMutablePointer(to: &storage) { try body(UnsafeMutableBufferPointer(start: $0, count: 1)) }
    }
}
let arguments = CommandLine.arguments
guard arguments.count == 4, let count = Int(arguments[1]), [33, 536_870_945].contains(count),
      ["fixed", "target", "oneShot"].contains(arguments[2]),
      ["identical", "neighbor", "uncentered"].contains(arguments[3]),
      arguments[2] != "oneShot" || arguments[3] == "identical" else {
    FileHandle.standardError.write(Data("Usage: replay 33|536870945 fixed|target|oneShot identical|neighbor|uncentered\n".utf8))
    exit(2)
}
let route = arguments[2]
let neighbor = arguments[3] == "neighbor"
let config = PCAConfig(center: arguments[3] != "uncentered")
let value = Float(bitPattern: 0x4b7fffff)
var rows = Array(repeating: ScalarRow(repeating: value), count: count)
if neighbor { rows[count - 1] = ScalarRow(repeating: value.nextUp) }
var record: [String: Any] = ["rows": count, "route": route, "inputBits": value.bitPattern,
                            "lastBits": rows[count - 1].storage.bitPattern, "provider": "default"]
if !config.center { record["center"] = false }
do {
    let model: PCAModel
    switch route {
    case "fixed":
        model = try PCAModel.fit(rows, components: 1, config: config)
    case "target":
        model = try PCAModel.fit(rows, varianceTarget: 0.5, maxComponents: 1, config: config)
    case "oneShot":
        model = try Operations.pca(rows, varianceTarget: 0.5, maxComponents: 1, config: config, whiten: true).model
    default: fatalError("unknown route")
    }
    record["result"] = "model"
    record["count"] = model.componentCount
    record["mean"] = model.mean
    record["meanBits"] = model.mean.map(\.bitPattern)
    record["axesBits"] = model.components.map(\.bitPattern)
    record["ratio"] = model.explainedVarianceRatio
    record["ratioBits"] = model.explainedVarianceRatio.map(\.bitPattern)
    record["variance"] = model.explainedVariance
    record["varianceBits"] = model.explainedVariance.map(\.bitPattern)
} catch let error as VectorError {
    record["result"] = "threw"
    record["kind"] = String(describing: error.kind)
    record["info"] = error.context.additionalInfo
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: record, options: [.prettyPrinted, .sortedKeys]))
