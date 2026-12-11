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
let count = Int(CommandLine.arguments[1])!
let input = Float(bitPattern: 0x4b7fffff)
let exactMean = Double(input)
let floatMean = (Double(count) * exactMean) / Double(count)
var record: [String:Any] = ["rows": count, "rowsIdentical":true, "columns": 1, "inputBits":input.bitPattern,
    "rowBytes":MemoryLayout<ScalarRow>.stride, "trueMean":exactMean, "roundedProductDividedByCount": floatMean]
let samples = Array(repeating: ScalarRow(repeating: input), count: count)
do {
    let model = try PCAModel.fit(samples, varianceTarget: 0.5, maxComponents: 1)
    record["result"] = "target returned a model"
    record["mean"] = model.mean
    record["ratio"] = model.explainedVarianceRatio
    record["variance"] = model.explainedVariance
} catch let error as VectorError {
    record["result"] = "threw"
    record["info"] = error.context.additionalInfo
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: record, options: [.prettyPrinted,.sortedKeys]))
