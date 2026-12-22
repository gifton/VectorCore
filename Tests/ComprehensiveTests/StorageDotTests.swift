import Testing
import VectorCore

// No dotProduct witness of its own. Only the isolated probes override the declared count.
struct DefaultDotStorage: VectorStorageOperations {
    typealias Scalar = Float
    var reportBorrow = false
    private var values: [Float]
    let count: Int

    init() { self.init(from: []) }
    init(repeating value: Float) { self.init(from: [value]) }
    init(from values: [Float]) { self.init(values, count: values.count) }
    init(_ values: [Float], count: Int) {
        self.values = values
        self.count = count
    }

    subscript(index: Int) -> Float {
        get { values[index] }
        set { values[index] = newValue }
    }

    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        if reportBorrow { trapStage("WIDTH_WITNESS storage borrow") }
        if values.isEmpty { return try body(UnsafeBufferPointer(start: nil, count: 0)) }
        return try values.withUnsafeBufferPointer(body)
    }

    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Float>) throws -> R) rethrows -> R {
        try values.withUnsafeMutableBufferPointer { try body($0) }
    }
}

@Suite struct StorageDotTests {
    private enum Empty: StaticDimension { static let value = 0 }
    private enum Odd: StaticDimension { static let value = 17 }

    @Test func dimensionDots() throws {
        try checkDots(Empty.self)
        try checkDots(Dim3.self)
        try checkDots(Odd.self)
    }

    private func checkDots<D: StaticDimension>(_ dimension: D.Type) throws {
        try checkDots(dimension, Float.self)
        try checkDots(dimension, Double.self)
        #if !(arch(x86_64) && (os(macOS) || targetEnvironment(macCatalyst)))
        try checkDots(dimension, Float16.self)
        #endif
    }

    private func checkDots<D: StaticDimension, E: BinaryFloatingPoint & SIMDScalar>(_ dimension: D.Type, _ element: E.Type) throws {
        let x = (0..<D.value).map { $0 + 1 }
        let y = x.reversed().map { $0 - 3 }
        let expected = E(zip(x, y).reduce(0) { $0 + $1.0 * $1.1 })
        for left in [StorageMode.hybrid, .heap] {
            let lhs = try DimensionStorage<D, E>(from: x.map(E.init), mode: left)
            for right in [StorageMode.hybrid, .heap] {
                let rhs = try DimensionStorage<D, E>(from: y.map(E.init), mode: right)
                #expect((lhs.dotProduct(rhs) - expected).isZero)
            }
        }
    }

    private func dot<S: VectorStorageOperations>(_ lhs: S, _ rhs: S) -> S.Scalar {
        lhs.dotProduct(rhs)
    }

    @Test func defaultDots() {
        let empty = DefaultDotStorage()
        #expect(dot(empty, empty).isZero)
        let lhs = DefaultDotStorage(from: [1, 2, 3])
        let rhs = DefaultDotStorage(from: [2, -3, 7])
        #expect((dot(lhs, rhs) - 17).isZero)
        #expect((Storage3(from: [1, 2, 3]).dotProduct(Storage3(from: [2, -3, 7])) - 17).isZero)
    }
}
