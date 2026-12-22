// VectorCore: Vector Storage Protocol
//
// Defines the storage abstraction for vectors
//

import Foundation

/// Protocol defining the storage interface for vectors
public protocol VectorStorage: Sendable {
    associatedtype Scalar: BinaryFloatingPoint

    /// Initialize with zeros
    init()

    /// Initialize with a repeating value
    init(repeating value: Scalar)

    /// Initialize from an array of values
    init(from values: [Scalar])

    /// Access elements by index
    subscript(index: Int) -> Scalar { get set }

    /// Number of elements in the storage
    var count: Int { get }

    /// Access the underlying buffer for optimized operations
    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Scalar>) throws -> R) rethrows -> R

    /// Mutate the underlying buffer
    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Scalar>) throws -> R) rethrows -> R
}

/// Protocol for storage types that support optimized operations
public protocol VectorStorageOperations: VectorStorage {
    /// Compute dot product with another storage
    func dotProduct(_ other: Self) -> Scalar
}

// MARK: - Storage Operations Extension

extension VectorStorageOperations where Scalar == Float {
    /// Computes the dot product using the active Float provider.
    /// - Precondition: Both storage counts and both borrowed buffer counts must agree.
    public func dotProduct(_ other: Self) -> Float {
        let width = count
        guard width == other.count else { fatalError("Dimensions must match") }
        var result: Float = 0
        self.withUnsafeBufferPointer { aBuffer in
            other.withUnsafeBufferPointer { bBuffer in
                guard aBuffer.count == width, bBuffer.count == width else {
                    fatalError("Buffer counts must match the storage dimension")
                }
                guard width > 0 else { return }
                result = SIMDOperations.FloatProvider.dot(
                    aBuffer.baseAddress!,
                    bBuffer.baseAddress!,
                    count: width
                )
            }
        }
        return result
    }
}
