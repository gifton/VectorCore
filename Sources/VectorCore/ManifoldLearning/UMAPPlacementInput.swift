internal struct UMAPPlacementSum {
    private(set) var value: Double = 0
    private var correction: Double = 0

    mutating func add(_ term: Double) {
        let adjusted = term - correction
        let next = value + adjusted
        correction = (next - value) - adjusted
        value = next
    }
}

internal struct UMAPPlacementInput {
    let referenceRows: [[Float]]
    let queryRows: [[Float]]
    let dimension: Int

    static func checkedSizes(queries: Int, references: Int, dimension: Int, neighbors: Int) throws
        -> (degree: Int, edges: Int, offsets: Int) {
        guard queries >= 0, references >= 1, references <= Int(Int32.max), dimension >= 1, neighbors >= 1 else {
            throw VectorError.invalidData("Invalid bipartite query/reference count, dimension or neighbor count")
        }
        let degree = min(neighbors, references)
        let offsets = try UMAPChecked.increment(queries, label: "placement offsets")
        _ = try UMAPChecked.count([offsets], stride: MemoryLayout<Int>.stride, label: "placement offsets")
        let edges = try UMAPChecked.count([queries, degree], stride: MemoryLayout<Double>.stride, label: "placement edges")
        _ = try UMAPChecked.count([references, dimension], stride: MemoryLayout<Double>.stride, label: "placement references")
        _ = try UMAPChecked.count([queries, dimension], stride: MemoryLayout<Double>.stride, label: "placement queries")
        return (degree, edges, offsets)
    }

    static func validate<Q: VectorProtocol, R: VectorProtocol>(
        _ queries: [Q], references: [R], neighbors: Int, metric: KNNGraph.Metric,
        coordinates: [Float]? = nil, dimensions: Int? = nil, graph: BipartiteKNNGraph? = nil
    ) throws -> Self where Q.Scalar == Float, R.Scalar == Float {
        try Task.checkCancellation()
        guard neighbors >= 1 else { throw VectorError.invalidDimension(neighbors, reason: "neighbors must be positive") }
        guard !references.isEmpty, references.count <= Int(Int32.max) else {
            throw VectorError.invalidDimension(references.count, reason: "reference count must be in 1...Int32.max")
        }
        if let dimensions, dimensions < 1 {
            throw VectorError.invalidDimension(dimensions, reason: "placement output dimension must be positive")
        }
        let dimension = references[0].scalarCount
        guard dimension >= 1 else { throw VectorError.invalidDimension(dimension, reason: "vector dimension must be positive") }
        for count in [references.count, queries.count] {
            _ = try UMAPChecked.count([count, dimension], stride: MemoryLayout<Float>.stride, label: "placement original rows")
            _ = try UMAPChecked.count([count], stride: MemoryLayout<[Float]>.stride, label: "placement row storage")
        }
        if graph == nil {
            _ = try checkedSizes(queries: queries.count, references: references.count, dimension: dimension, neighbors: neighbors)
        }
        var coordinateCount: Int?
        if let dimensions {
            coordinateCount = try UMAPChecked.count([references.count, dimensions], stride: MemoryLayout<Float>.stride,
                                                   label: "placement reference coordinates")
            _ = try UMAPChecked.count([queries.count, dimensions], stride: MemoryLayout<Float>.stride,
                                      label: "placement result coordinates")
        }
        try validateShapes(references, dimension: dimension, side: "reference")
        try validateShapes(queries, dimension: dimension, side: "query")
        if let coordinateCount, coordinates?.count != coordinateCount {
            throw VectorError.invalidData("Reference coordinate count must equal referenceCount * dimensions")
        }
        if let graph, graph.queryCount != queries.count || graph.referenceCount != references.count {
            throw VectorError.invalidData("Bipartite graph query/reference counts do not match the vectors")
        }
        let referenceRows = try pack(references, dimension: dimension, side: "reference")
        let queryRows = try pack(queries, dimension: dimension, side: "query")
        if let coordinates, let dimensions {
            for row in references.indices {
                if row % 256 == 0 { try Task.checkCancellation() }
                for axis in 0..<dimensions where !coordinates[row * dimensions + axis].isFinite {
                    throw VectorError.invalidData("Nonfinite reference coordinate at row \(row), component \(axis)")
                }
            }
            try Task.checkCancellation()
        }
        if metric == .cosine {
            try rejectZeroRows(referenceRows, side: "reference")
            try rejectZeroRows(queryRows, side: "query")
        }
        try Task.checkCancellation()
        return Self(referenceRows: referenceRows, queryRows: queryRows, dimension: dimension)
    }

    private static func validateShapes<V: VectorProtocol>(_ rows: [V], dimension: Int, side: String) throws {
        for row in rows.indices {
            if row % 256 == 0 { try Task.checkCancellation() }
            guard rows[row].scalarCount == dimension else {
                throw VectorError.invalidData("Placement \(side) row \(row) has inconsistent vector dimension")
            }
        }
        try Task.checkCancellation()
    }

    private static func pack<V: VectorProtocol>(_ rows: [V], dimension: Int, side: String) throws -> [[Float]]
        where V.Scalar == Float {
        var result: [[Float]] = []
        result.reserveCapacity(rows.count)
        for row in rows.indices {
            if row % 256 == 0 { try Task.checkCancellation() }
            let values = try rows[row].withUnsafeBufferPointer { buffer -> [Float] in
                guard buffer.count == dimension else {
                    throw VectorError.invalidData("Placement \(side) row \(row) buffer count disagrees with dimension")
                }
                for component in buffer.indices where !buffer[component].isFinite {
                    throw VectorError.invalidData("Nonfinite \(side) row \(row), component \(component)")
                }
                return Array(buffer)
            }
            result.append(values)
        }
        try Task.checkCancellation()
        return result
    }

    private static func rejectZeroRows(_ rows: [[Float]], side: String) throws {
        for row in rows.indices {
            if row % 256 == 0 { try Task.checkCancellation() }
            guard rows[row].contains(where: { !$0.isZero }) else {
                throw VectorError.invalidData("Cosine \(side) row \(row) is a zero vector")
            }
        }
        try Task.checkCancellation()
    }
}
