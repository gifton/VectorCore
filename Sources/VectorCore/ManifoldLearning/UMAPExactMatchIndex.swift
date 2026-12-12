/// Per-call lookup over original, validated Float rows. Hashes only select candidates;
/// UMAPPlacementExactMatchTests exercises full verification, signed zeros and lowest-index copies.
internal struct UMAPExactMatchIndex {
    private let referenceRows: [[Float]]
    private var buckets: [Int: [Int]] = [:]

    init(referenceRows: [[Float]]) throws {
        self.referenceRows = referenceRows
        for index in referenceRows.indices {
            if index % 256 == 0 { try Task.checkCancellation() }
            buckets[Self.fingerprint(referenceRows[index]), default: []].append(index)
        }
        try Task.checkCancellation()
    }

    func referenceIndex(matching query: [Float]) throws -> Int? {
        let candidates = buckets[Self.fingerprint(query)] ?? []
        return try Self.firstMatch(query: query, candidates: candidates, referenceRows: referenceRows)
    }

    // Internal contract: candidates are valid reference indices in ascending order,
    // as appended by init. Returning the first full match therefore selects the lowest ID.
    // The collision test exercises this production helper with a bucket of unrelated rows.
    static func firstMatch(query: [Float], candidates: [Int], referenceRows: [[Float]]) throws -> Int? {
        for (position, index) in candidates.enumerated() {
            if position % 256 == 0 { try Task.checkCancellation() }
            if query.elementsEqual(referenceRows[index]) { return index }
        }
        try Task.checkCancellation()
        return nil
    }

    private static func fingerprint(_ row: [Float]) -> Int {
        var hasher = Hasher()
        hasher.combine(row.count)
        for element in row { hasher.combine(element.isZero ? UInt32(0) : element.bitPattern) }
        return hasher.finalize()
    }
}
