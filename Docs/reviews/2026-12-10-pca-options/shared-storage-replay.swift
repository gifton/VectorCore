import Foundation
import VectorCore

final class ScalarCell: @unchecked Sendable {
    private let lock = NSLock()
    private let immutable: Float?
    private var entry: Float
    init(_ x: Float, immutable: Bool = false) {
        self.immutable = immutable ? x : nil
        self.entry = x
    }
    var value: Float {
        get { immutable ?? lock.withLock { entry } }
        set { precondition(immutable == nil); lock.withLock { entry = newValue } }
    }
}

struct ReferenceRow: VectorProtocol {
    let cell: ScalarCell
    var scalarCount: Int { 1 }
    var storage: Float {
        get { cell.value }
        nonmutating set { cell.value = newValue }
    }
    init() { cell = ScalarCell(0) }
    init(cell: ScalarCell) { self.cell = cell }
    init(repeating value: Float) { cell = ScalarCell(value) }
    init(_ array: [Float]) throws {
        guard array.count == 1 else {
            throw VectorError.dimensionMismatch(expected: 1, actual: array.count)
        }
        cell = ScalarCell(array[0])
    }
    init(from decoder: any Decoder) throws {
        cell = ScalarCell(try decoder.singleValueContainer().decode(Float.self))
    }
    func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(storage)
    }
    static func ==(lhs: Self, rhs: Self) -> Bool { lhs.storage == rhs.storage }
    func hash(into hasher: inout Hasher) { hasher.combine(storage) }
    func toArray() -> [Float] { [storage] }
    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        let v = storage
        return try withUnsafePointer(to: v) { try body(UnsafeBufferPointer(start: $0, count: 1)) }
    }
    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Float>) throws -> R) rethrows -> R {
        var values = toArray()
        defer { storage = values[0] }
        return try values.withUnsafeMutableBufferPointer { try body($0) }
    }
}

struct UpdatingProvider: LinearAlgebraProvider {
    let last: ScalarCell
    let replacement: Float
    let underlying: any LinearAlgebraProvider
    func svdThin(_ a: [Float], rows: Int, columns: Int) throws -> SingularValueDecomposition {
        let factors = try underlying.svdThin(a, rows: rows, columns: columns)
        last.value = replacement
        return factors
    }
    func qrThin(_ a: [Float], rows: Int, columns: Int) throws -> QRFactorization {
        try underlying.qrThin(a, rows: rows, columns: columns)
    }
    func symmetricEigen(_ a: [Float], dimension: Int, computeEigenvectors: Bool) throws -> SymmetricEigenDecomposition {
        try underlying.symmetricEigen(a, dimension: dimension, computeEigenvectors: computeEigenvectors)
    }
}


let args = CommandLine.arguments
guard args.count==4, let n=Int(args[1]), ["fixed","target"].contains(args[2]), ["distinctToEqual","equalToDistinct"].contains(args[3]) else { exit(2) }
let value: Float = 16_777_215
let first=ReferenceRow(cell: ScalarCell(value, immutable: true))
let last=ReferenceRow(repeating:args[3] == "distinctToEqual" ? value.nextUp : value)
let replacement: Float = args[3] == "distinctToEqual" ? value : value.nextUp
var rows=Array(repeating:first, count:n)
rows[n-1]=last
let op=UpdatingProvider(last:last.cell,replacement:replacement,underlying:LAPACKLinearAlgebraProvider())
let before=rows[n-1].storage
var record: [String: Any]=["rows":n,"beforeLast":before,"first":first.storage,"route":args[2],"case":args[3]]
do {
    let m = try Operations.$linearAlgebraProvider.withValue(op) {
        if args[2]=="fixed" { return try PCAModel.fit(rows, components:1) }
        return try PCAModel.fit(rows,varianceTarget:0.5,maxComponents:1)
    }
    record["result"]="model"; record["count"]=m.componentCount
    record["meanBits"]=m.mean.map { String($0.bitPattern,radix:16) }
    record["ratioBits"]=m.explainedVarianceRatio.map { String($0.bitPattern,radix:16) }
} catch let error as VectorError {
    record["result"]="error"; record["fields"]=error.context.additionalInfo
}
record["afterLast"]=rows[n-1].storage
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject:record,options:[.prettyPrinted,.sortedKeys]))
