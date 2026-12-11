import Foundation
import Testing
@testable import VectorCore

// All mutable witness state is accessed under lock; cancellation policy is immutable.
final class PlacementAccessWitness: @unchecked Sendable {
    private let lock = NSLock()
    private var counts: [String: Int] = [:]
    let cancelOnBorrow: Bool

    init(cancelOnBorrow: Bool = false) { self.cancelOnBorrow = cancelOnBorrow }

    func record(_ kind: String) {
        lock.lock()
        counts[kind, default: 0] += 1
        let cancel = cancelOnBorrow && kind == "borrow" && counts[kind] == 1
        lock.unlock()
        if cancel { withUnsafeCurrentTask { $0?.cancel() } }
    }

    var snapshot: [String: Int] {
        lock.lock()
        defer { lock.unlock() }
        return counts
    }
}

// Uses VectorProtocol's allocating default subscript deliberately. The placement
// builder must borrow once per row instead of calling that subscript per pair/component.
struct PlacementAccessVector: VectorProtocol {
    var storage: [Float]
    let witness: PlacementAccessWitness
    var reportedCount: Int?
    var scalarCount: Int { witness.record("shape"); return reportedCount ?? storage.count }

    init() { self.init([0]) }
    init(_ array: [Float]) { storage = array; witness = PlacementAccessWitness() }
    init(repeating value: Float) { self.init([value]) }
    init(_ array: [Float], witness: PlacementAccessWitness, reportedCount: Int? = nil) {
        storage = array
        self.witness = witness
        self.reportedCount = reportedCount
    }

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.storage.map(\.bitPattern) == rhs.storage.map(\.bitPattern) }
    func hash(into hasher: inout Hasher) { for x in storage { hasher.combine(x.bitPattern) } }
    init(from decoder: any Decoder) throws { self.init(try decoder.singleValueContainer().decode([Float].self)) }
    func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(storage)
    }
    func toArray() -> [Float] { witness.record("array"); return storage }
    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        witness.record("borrow")
        return try storage.withUnsafeBufferPointer(body)
    }
    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Float>) throws -> R) rethrows -> R {
        witness.record("mutable")
        return try storage.withUnsafeMutableBufferPointer { try body($0) }
    }
}

enum UMAPPlacementFixtures {
    static func rows(_ values: [[Float]]) -> [DynamicVector] { values.map(DynamicVector.init) }

    static func errorContains(_ text: String, operation: () throws -> Void) {
        do {
            try operation()
            Issue.record("Expected invalid data mentioning \(text)")
        } catch let error as VectorError {
            #expect(error.kind == .invalidData)
            let message = error.context.additionalInfo["message"] ?? ""
            #expect(message.contains(text))
        } catch {
            Issue.record("Unexpected error: \(error)")
        }
    }
}
