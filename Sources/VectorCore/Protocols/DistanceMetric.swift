//
//  DistanceMetric.swift
//  VectorCore
//
//  Protocol for distance metrics used in vector operations
//

import Foundation

@inlinable
@inline(__always)
internal func requireDistanceWidth(_ actual: Int, matching expected: Int) {
    guard actual == expected else {
        fatalError("Distance vectors must share a dimension (expected \(expected), got \(actual))")
    }
}

/// Validate all rows before dispatch, including custom witnesses and parallel work.
internal func requireDistanceWidths<V: VectorProtocol>(_ rows: [V], matching width: Int) {
    for row in rows { requireDistanceWidth(row.scalarCount, matching: width) }
}

/// Protocol for distance metrics between vectors
public protocol DistanceMetric<Scalar>: Sendable {
    /// The scalar type for distance calculations
    associatedtype Scalar: BinaryFloatingPoint

    /// Calculate distance between two vectors
    /// - Parameters:
    ///   - a: First vector
    ///   - b: Second vector
    /// - Returns: Distance between vectors
    /// - Precondition: Both vectors must have the same dimension
    func distance<V: VectorProtocol>(_ a: V, _ b: V) -> Scalar
    where V.Scalar == Scalar

    /// Optional relevance interpretation of a distance produced by this metric.
    /// The default is nil. Custom witnesses define their own domain and range;
    /// scores do not affect distance ranking and are not calibrated probabilities.
    /// A requirement ensures generic/existential witness dispatch, exercised by
    /// SearchResultScoreContractTests.customWitnessDispatchAndUnknownContext.
    func relevanceScore(for distance: Scalar) -> Scalar?

    /// Metric name for identification
    var name: String { get }

    /// Unique identifier for the metric
    var identifier: String { get }

    /// Batch distance computation from query to multiple candidates.
    /// Promoted to a protocol requirement to enable polymorphic GPU dispatch
    /// via witness-table lookup on `any DistanceMetric`.
    /// - Precondition: Each candidate must have the same dimension as the query.
    func batchDistance<V: VectorProtocol>(
        query: V,
        candidates: [V]
    ) -> [Scalar] where V.Scalar == Scalar
}

// MARK: - Default Implementations

public extension DistanceMetric {
    var identifier: String { name }

    func relevanceScore(for distance: Scalar) -> Scalar? { nil }

    /// Batch distance computation with default implementation
    func batchDistance<V: VectorProtocol>(
        query: V,
        candidates: [V]
    ) -> [Scalar] where V.Scalar == Scalar {
        guard !candidates.isEmpty else { return [] }
        requireDistanceWidths(candidates, matching: query.scalarCount)
        return candidates.map { distance(query, $0) }
    }
}
