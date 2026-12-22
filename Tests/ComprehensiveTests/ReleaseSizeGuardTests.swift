import VectorCoreTestSupport
import Foundation
import Testing
@testable import VectorCore

/// Each child announces the call, then supplies a short output buffer or mismatched vector widths.
/// The parent requires signal termination with the named diagnostic and no return marker.
/// Width probes also reject any custom witness entry.
/// For the kernel families the output buffer is the first 4 slots of a 16-Float
/// shared mapping filled with a sentinel, so the parent also requires every slot (including the 4 "given" ones) to be
/// byte-identical afterwards: the guard runs before any write. The suite runs on the Debug and the Release CI rows;
/// the Release row is the one that exercised the former `#if DEBUG`-only asserts.
@Suite("Release-active size guards") struct ReleaseSizeGuardTests {
    static let sentinel: Float = -12345.0
    static let candidateCount = 8
    static let shortCount = 4

    static let kernelScenarios: [String] = [
        "mixed.euclidean.512.fp16q", "mixed.euclidean.512.fp32q",
        "mixed.euclidean.768.fp16q", "mixed.euclidean.768.fp32q",
        "mixed.euclidean.1536.fp16q", "mixed.euclidean.1536.fp32q",
        "mixed.dot.512", "mixed.dot.768", "mixed.dot.1536",
        "mixed.dotFP16.512", "mixed.dotFP16.768", "mixed.dotFP16.1536",
        "mixed.dotMixed.512", "mixed.dotMixed.768", "mixed.dotMixed.1536",
        "mixed.euclideanBlocked.512.fp16q", "mixed.euclideanBlocked.512.fp32q",
        "mixed.euclideanBlocked.768.fp16q", "mixed.euclideanBlocked.768.fp32q",
        "mixed.euclideanBlocked.1536.fp16q", "mixed.euclideanBlocked.1536.fp32q",
        "soa.euclid2_blocked", "soa.euclid2_blocked_4way", "soa.euclid2_tiled",
        "soa.dot_blocked_2way", "soa.dot_blocked_4way", "soa.dot_tiled",
        "soa.cosine_fused_blocked_2way", "soa.cosine_fused_blocked_4way", "soa.cosine_fused_tiled"
    ]
    static let matrixScenarios: [String] = [
        "matrix.euclidean.shortCandidateRow", "matrix.euclidean.shortQueryRow", "matrix.cosine.shortCandidateRow"
    ]

    static let builtins: [String: any DistanceMetric<Float>] = [
        "euclidean": EuclideanDistance(), "cosine": CosineDistance(), "dot": DotProductDistance(),
        "manhattan": ManhattanDistance(), "chebyshev": ChebyshevDistance(), "hamming": HammingDistance(),
        "minkowski": MinkowskiDistance(p: 3)
    ]
    static let widthRoutes = builtins.keys.sorted().flatMap { ["direct.\($0)", "batch.\($0)"] } + [
        "emptyDirect", "emptyBatch", "defaultBatch", "topHeap", "topSort", "batchCandidate", "batchQuery",
        "serialHeap", "serialSort", "parallelHeap", "parallelSort", "arrayNearest",
        "pair99", "pair100", "arrayPair99", "arrayPair100",
        "defaultCollection", "defaultQuery", "simpleQuery", "simpleEuclidean",
        "storage.logical", "storage.left", "storage.right", "storage.both", "storage.empty", "storage.missing"
    ]

    @Test(.serialized, .enabled(if: childProbeProcessesSupported, "Requires macOS child-process isolation"), arguments: widthRoutes)
    func shortFirst(route: String) throws { try runChild("width.32.\(route)", checksSentinel: false) }

    @Test(.serialized, .enabled(if: childProbeProcessesSupported, "Requires macOS child-process isolation"), arguments: widthRoutes)
    func longFirst(route: String) throws { try runChild("width.512.\(route)", checksSentinel: false) }

    // A valid prefix catches first-row-only checks and any witness calls before a later mismatch.
    private static func runWidth(_ scenario: String) async throws {
        let parts = scenario.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[1] == "32" || parts[1] == "512" else { throw unknown(scenario) }
        let query = DynamicVector(dimension: parts[1] == "32" ? 32 : 512)
        let other = DynamicVector(dimension: parts[1] == "32" ? 512 : 32)
        let route = String(parts[2])
        let metric = WidthProbeMetric()
        func rows(_ count: Int) -> [DynamicVector] { Array(repeating: query, count: count - 1) + [other] }

        switch route {
        case let name where name.hasPrefix("storage."):
            try runStorageWidth(name, first: query.scalarCount, second: other.scalarCount)
        case "emptyDirect", "emptyBatch":
            let empty = DynamicVector()
            let first = query.scalarCount == 32 ? empty : query
            let second = query.scalarCount == 32 ? other : empty
            if route == "emptyDirect" {
                _ = EuclideanDistance().distance(first, second)
            } else {
                _ = EuclideanDistance().batchDistance(query: first, candidates: [first, second])
            }
        case "defaultBatch":
            _ = metric.batchDistance(query: query, candidates: rows(2))
        case "topHeap", "topSort":
            _ = TopKSelection.nearest(k: route == "topHeap" ? 1 : 2, query: query, candidates: rows(20), metric: metric)
        case "batchCandidate":
            _ = TopKSelection.batchNearest(k: 1, queries: [query], candidates: rows(2), metric: metric)
        case "batchQuery":
            _ = TopKSelection.batchNearest(k: 1, queries: rows(2), candidates: [query], metric: metric)
        case "serialHeap", "serialSort", "parallelHeap", "parallelSort":
            try await BatchOperations.updateConfiguration {
                $0.parallelThreshold = route.hasPrefix("parallel") ? 20 : 21
                $0.minimumChunkSize = 1
            }
            _ = await BatchOperations.findNearest(to: query, in: rows(20), k: route.hasSuffix("Heap") ? 1 : 2, metric: metric)
        case "arrayNearest":
            _ = await rows(2).findNearest(to: query, k: 1, metric: metric)
        case "pair99", "pair100":
            _ = await BatchOperations.pairwiseDistances(rows(route == "pair99" ? 99 : 100), metric: metric)
        case "arrayPair99", "arrayPair100":
            _ = await rows(route == "arrayPair99" ? 99 : 100).pairwiseDistances(metric: metric)
        case "defaultCollection", "defaultQuery":
            let values = route == "defaultQuery" ? [other] : rows(2)
            _ = WidthCollection(values: values).search(query: query, k: 1, metric: metric)
        case "simpleQuery", "simpleEuclidean":
            let collection = SimpleVectorCollection<DynamicVector>(dimension: other.scalarCount)
            try collection.add(id: 0, vector: other)
            if route == "simpleQuery" {
                _ = collection.search(query: query, k: 1, metric: metric)
            } else {
                _ = collection.searchEuclidean(query: query, k: 1)
            }
        default:
            let call = route.split(separator: ".")
            guard call.count == 2, let builtin = builtins[String(call[1])] else { throw unknown(scenario) }
            if call[0] == "direct" {
                _ = builtin.distance(query, other)
            } else {
                _ = builtin.batchDistance(query: query, candidates: rows(2))
            }
        }
    }

    private static func runStorageWidth(_ route: String, first: Int, second: Int) throws {
        func storage(_ actual: Int, reporting count: Int) -> DefaultDotStorage {
            var value = DefaultDotStorage(Array(repeating: 1, count: actual), count: count)
            value.reportBorrow = route == "storage.logical"
            return value
        }
        let lhs = storage(first, reporting: first)
        let rhs = storage(second, reporting: second)
        switch route {
        case "storage.logical": _ = lhs.dotProduct(rhs)
        case "storage.left": _ = storage(first, reporting: second).dotProduct(rhs)
        case "storage.right": _ = lhs.dotProduct(storage(second, reporting: first))
        case "storage.both":
            let invalid = storage(first, reporting: second)
            _ = invalid.dotProduct(invalid)
        case "storage.empty", "storage.missing":
            let width = route == "storage.empty" ? 0 : 1
            let a = storage(first < second ? 0 : 1, reporting: width)
            let b = storage(first < second ? 1 : 0, reporting: width)
            _ = a.dotProduct(b)
        default: throw unknown(route)
        }
    }

    @Test func emptyWidthsAndNoOps() async {
        let empty = NilBaseVector()
        let query = DynamicVector(dimension: 32)
        let other = DynamicVector(dimension: 512)
        for (name, metric) in Self.builtins {
            let expected: Float = name == "cosine" ? 1 : (name == "dot" ? -0.0 : 0)
            #expect(metric.distance(empty, empty).bitPattern == expected.bitPattern)
            #expect(metric.batchDistance(query: empty, candidates: [empty]).map(\.bitPattern) == [expected.bitPattern])
            #expect(metric.batchDistance(query: query, candidates: []).isEmpty)
        }
        for k in [0, -1] {
            #expect(TopKSelection.nearest(k: k, query: query, candidates: [other]).isEmpty)
            let batch = TopKSelection.batchNearest(k: k, queries: [query, other], candidates: [query, other])
            #expect(batch.map(\.count) == [0, 0])
            #expect(await [other].findNearest(to: query, k: k).isEmpty)
            let collection = WidthCollection(values: [query]).searchEuclidean(query: query, k: k)
            #expect(collection.ids.isEmpty && collection.candidatesSearched == 1)
        }
        #expect(TopKSelection.batchNearest(k: 1, queries: [], candidates: [query, other]).isEmpty)
        #expect(TopKSelection.batchNearest(k: 1, queries: [query, other], candidates: []).map(\.count) == [0, 0])
        #expect(await BatchOperations.findNearest(to: query, in: [], k: 1).isEmpty)
        #expect(await [DynamicVector]().pairwiseDistances().isEmpty)
        #expect(SimpleVectorCollection<DynamicVector>(dimension: 512).searchEuclidean(query: query, k: 1).isEmpty)
    }

    @Test func equalWidths() async throws {
        func expectFivesThenZero(_ values: [Float], count: Int) throws {
            try #require(values.count == count)
            let five: Float = 5
            for value in values.dropLast() {
                #expect(value.isFinite && abs(value - five) <= five.ulp)
            }
            #expect(values.last?.bitPattern == Float.zero.bitPattern)
        }

        let origin = DynamicVector([0, 0])
        let point = DynamicVector([3, 4])
        let candidates = [point, origin]
        try expectFivesThenZero(EuclideanDistance().batchDistance(query: origin, candidates: candidates), count: 2)
        #expect(TopKSelection.batchNearest(k: 3, queries: candidates, candidates: candidates).map(\.indices) == [[0, 1], [1, 0]])
        #expect(await candidates.findNearest(to: origin, k: 3).map(\.index) == [1, 0])
        #expect(WidthCollection(values: candidates).searchEuclidean(query: origin, k: 1).ids == [1])
        for n in [99, 100] {
            let rows = Array(repeating: origin, count: n - 1) + [point]
            let distances = await rows.pairwiseDistances()
            #expect(distances.count == n)
            let lastRow = try #require(distances.last)
            try expectFivesThenZero(lastRow, count: n)
        }
    }

    static func diagnostic(for scenario: String) -> String {
        if scenario.hasSuffix(".storage.logical") { return "Dimensions must match" }
        if scenario.contains(".storage.") { return "Buffer counts must match the storage dimension" }
        if scenario.hasPrefix("width.") { return "Distance vectors must share a dimension" }
        if scenario.hasPrefix("mixed.dotFP16.") || scenario.hasPrefix("mixed.dotMixed.") {
            return "MixedPrecision batch output capacity must cover the candidate count"
        }
        if scenario.hasPrefix("mixed.") { return "MixedPrecision batch results capacity must cover vectorCount" }
        if scenario.hasPrefix("soa.") { return "SoA batch output capacity must cover the candidate count" }
        return "MatrixDistance rows must share a dimension"
    }

    @Test(.enabled(if: childProbeProcessesSupported, "Requires macOS child-process isolation"), arguments: kernelScenarios)
    func kernelTrapsBeforeWriting(scenario: String) throws { try runChild(scenario, checksSentinel: true) }

    @Test(.enabled(if: childProbeProcessesSupported, "Requires macOS child-process isolation"), arguments: matrixScenarios)
    func matrixRowsOfUnequalLengthTrap(scenario: String) throws { try runChild(scenario, checksSentinel: false) }

    private func runChild(_ scenario: String, checksSentinel: Bool) throws {
        let stem = FileManager.default.temporaryDirectory
            .appendingPathComponent("SizeGuard-\(scenario)-\(UUID().uuidString)").path
        let shared = stem + ".buffer"
        let initial = Array(repeating: Self.sentinel, count: 16).withUnsafeBytes { Data($0) }
        try initial.write(to: URL(fileURLWithPath: shared))
        defer { try? FileManager.default.removeItem(atPath: shared) }
        var env = ProcessInfo.processInfo.environment
        env["SIZE_GUARD_CHILD"] = scenario
        env["SIZE_GUARD_SHARED"] = shared
        env["SWIFT_BACKTRACE"] = "enable=no"
        _ = FileManager.default.createFile(atPath: stem + ".log", contents: nil)
        let output = try FileHandle(forWritingTo: URL(fileURLWithPath: stem + ".log"))
        let process = try launchChildProbe(.swiftTesting(filter: "ReleaseSizeGuardTests/childProbe"),
                                           environment: env, output: output, deadline: ChildProbeBudget.standard.deadline, cleanup: ChildProbeBudget.standard.cleanup)
        try output.close()
        let log = try String(contentsOfFile: stem + ".log", encoding: .utf8)
        try #require(!process.timedOut, "\(scenario): child deadline\n\(log.suffix(1500))")
        let outcome = "\(scenario): status \(process.statusDescription) reason \(process.reasonDescription)\n\(log.suffix(1500))"
        #expect(process.terminationReason == .uncaughtSignal, "\(outcome)")
        #expect(log.contains("SIZE_GUARD_BEGIN \(scenario)"), "\(scenario): the child never reached the call\n\(log.suffix(1500))")
        #expect(!log.contains("SIZE_GUARD_RETURNED"), "\(scenario): the call returned")
        #expect(log.contains(Self.diagnostic(for: scenario)), "\(scenario): diagnostic missing\n\(log.suffix(1500))")
        #expect(!log.contains("WIDTH_WITNESS"), "\(scenario): custom metric or storage borrow entered before validation")
        if checksSentinel {
            #expect(try Data(contentsOf: URL(fileURLWithPath: shared)) == initial, "\(scenario): output written before the guard")
        }
        try? FileManager.default.removeItem(atPath: stem + ".log")
    }

    // MARK: Child

    @Test func childProbe() async throws {
        guard let scenario = ProcessInfo.processInfo.environment["SIZE_GUARD_CHILD"] else { return }
        if scenario.hasPrefix("width.") {
            print("SIZE_GUARD_BEGIN \(scenario)"); fflush(stdout)
            try await Self.runWidth(scenario)
            print("SIZE_GUARD_RETURNED \(scenario)"); fflush(stdout)
            return
        }
        let fd = open(ProcessInfo.processInfo.environment["SIZE_GUARD_SHARED"]!, O_RDWR)
        guard fd >= 0 else { throw NSError(domain: "SizeGuard open", code: 1) }
        defer { close(fd) }
        let mapping = mmap(nil, 64, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
        guard mapping != MAP_FAILED, let mapping else { throw NSError(domain: "SizeGuard mmap", code: 1) }
        defer { munmap(mapping, 64) }
        let short = UnsafeMutableBufferPointer(start: mapping.assumingMemoryBound(to: Float.self), count: Self.shortCount)
        print("SIZE_GUARD_BEGIN \(scenario)"); fflush(stdout)
        try Self.run(scenario, into: short)
        print("SIZE_GUARD_RETURNED \(scenario)"); fflush(stdout)
    }

    private static func values(_ width: Int, _ k: Int) -> [Float] { (0..<width).map { Float(($0 + k) % 7) * 0.25 } }

    private static func unknown(_ scenario: String) -> Error { NSError(domain: "SizeGuard unknown scenario \(scenario)", code: 1) }

    /// `mixed.<kind>.<dimension>[.<query>]` dispatches on the dimension; `soa.<kernel>`; `matrix.<metric>.<shape>`.
    private static func run(_ scenario: String, into results: UnsafeMutableBufferPointer<Float>) throws {
        let parts = scenario.split(separator: ".").map(String.init)
        guard let family = parts.first else { throw unknown(scenario) }
        let rest = Array(parts.dropFirst())
        let kind = rest.filter { Int($0) == nil }.joined(separator: ".")
        switch family {
        case "mixed":
            switch rest.first(where: { Int($0) != nil }) {
            case "512": try runMixed512(kind, into: results)
            case "768": try runMixed768(kind, into: results)
            case "1536": try runMixed1536(kind, into: results)
            default: throw unknown(scenario)
            }
        case "soa": try runSoA(kind, into: results)
        case "matrix": try runMatrix(kind)
        default: throw unknown(scenario)
        }
    }

    private static func runMixed512(_ kind: String, into results: UnsafeMutableBufferPointer<Float>) throws {
        typealias MP = MixedPrecisionKernels
        let rows = try (0..<candidateCount).map { try Vector512Optimized(values(512, $0)) }
        let soa = try MP.SoA512FP16(vectors: rows)
        let fp16 = rows.map { MP.Vector512FP16(from: $0) }
        switch kind {
        case "euclidean.fp16q": MP.batchEuclidean512(query: fp16[0], candidates: soa, results: results)
        case "euclidean.fp32q": MP.batchEuclidean512(query: rows[0], candidates: soa, results: results)
        case "dot": MP.batchDotProductSoA(query: rows[0], candidates: soa, results: results)
        case "euclideanBlocked.fp16q": MP.batchEuclideanBlocked512(query: fp16[0], candidates: soa, results: results)
        case "euclideanBlocked.fp32q": MP.batchEuclideanBlocked512(query: rows[0], candidates: soa, results: results)
        case "dotFP16": MP.batchDotFP16_512(query: rows[0], candidates: fp16, out: results)
        case "dotMixed": MP.batchDotMixed512(query: rows[0], candidates: fp16, out: results)
        default: throw unknown("mixed.\(kind).512")
        }
    }

    private static func runMixed768(_ kind: String, into results: UnsafeMutableBufferPointer<Float>) throws {
        typealias MP = MixedPrecisionKernels
        let rows = try (0..<candidateCount).map { try Vector768Optimized(values(768, $0)) }
        let soa = try MP.SoA768FP16(vectors: rows)
        let fp16 = rows.map { MP.Vector768FP16(from: $0) }
        switch kind {
        case "euclidean.fp16q": MP.batchEuclidean768(query: fp16[0], candidates: soa, results: results)
        case "euclidean.fp32q": MP.batchEuclidean768(query: rows[0], candidates: soa, results: results)
        case "dot": MP.batchDotProductSoA(query: rows[0], candidates: soa, results: results)
        case "euclideanBlocked.fp16q": MP.batchEuclideanBlocked768(query: fp16[0], candidates: soa, results: results)
        case "euclideanBlocked.fp32q": MP.batchEuclideanBlocked768(query: rows[0], candidates: soa, results: results)
        case "dotFP16": MP.batchDotFP16_768(query: rows[0], candidates: fp16, out: results)
        case "dotMixed": MP.batchDotMixed768(query: rows[0], candidates: fp16, out: results)
        default: throw unknown("mixed.\(kind).768")
        }
    }

    private static func runMixed1536(_ kind: String, into results: UnsafeMutableBufferPointer<Float>) throws {
        typealias MP = MixedPrecisionKernels
        let rows = try (0..<candidateCount).map { try Vector1536Optimized(values(1536, $0)) }
        let soa = try MP.SoA1536FP16(vectors: rows)
        let fp16 = rows.map { MP.Vector1536FP16(from: $0) }
        switch kind {
        case "euclidean.fp16q": MP.batchEuclidean1536(query: fp16[0], candidates: soa, results: results)
        case "euclidean.fp32q": MP.batchEuclidean1536(query: rows[0], candidates: soa, results: results)
        case "dot": MP.batchDotProductSoA(query: rows[0], candidates: soa, results: results)
        case "euclideanBlocked.fp16q": MP.batchEuclideanBlocked1536(query: fp16[0], candidates: soa, results: results)
        case "euclideanBlocked.fp32q": MP.batchEuclideanBlocked1536(query: rows[0], candidates: soa, results: results)
        case "dotFP16": MP.batchDotFP16_1536(query: rows[0], candidates: fp16, out: results)
        case "dotMixed": MP.batchDotMixed1536(query: rows[0], candidates: fp16, out: results)
        default: throw unknown("mixed.\(kind).1536")
        }
    }

    private static func runSoA(_ kernel: String, into out: UnsafeMutableBufferPointer<Float>) throws {
        let rows = try (0..<candidateCount).map { try Vector512Optimized(values(512, $0)) }
        let soa = SoA<Vector512Optimized>(vectors: rows)
        let q = rows[0]
        switch kernel {
        case "euclid2_blocked": BatchKernels_SoA.euclid2_blocked(query: q, soa: soa, out: out)
        case "euclid2_blocked_4way": BatchKernels_SoA.euclid2_blocked_4way(query: q, soa: soa, out: out)
        case "euclid2_tiled": BatchKernels_SoA.euclid2_tiled(query: q, soa: soa, out: out)
        case "dot_blocked_2way": BatchKernels_SoA.dot_blocked_2way(query: q, soa: soa, out: out)
        case "dot_blocked_4way": BatchKernels_SoA.dot_blocked_4way(query: q, soa: soa, out: out)
        case "dot_tiled": BatchKernels_SoA.dot_tiled(query: q, soa: soa, out: out)
        case "cosine_fused_blocked_2way": BatchKernels_SoA.cosine_fused_blocked_2way(query: q, queryNorm: 1, soa: soa, out: out)
        case "cosine_fused_blocked_4way": BatchKernels_SoA.cosine_fused_blocked_4way(query: q, queryNorm: 1, soa: soa, out: out)
        case "cosine_fused_tiled": BatchKernels_SoA.cosine_fused_tiled(query: q, queryNorm: 1, soa: soa, out: out)
        default: throw unknown("soa.\(kernel)")
        }
    }

    private static func runMatrix(_ shape: String) throws {
        let full = DynamicVector([1, 2, 3]), short = DynamicVector([1, 2])
        switch shape {
        case "euclidean.shortCandidateRow": _ = MatrixDistance.euclideanSquaredMatrix(queries: [full], candidates: [full, short])
        case "euclidean.shortQueryRow": _ = MatrixDistance.euclideanSquaredMatrix(queries: [full, short], candidates: [full])
        case "cosine.shortCandidateRow": _ = MatrixDistance.cosineDistanceMatrix(queries: [full], candidates: [full, short])
        default: throw unknown("matrix.\(shape)")
        }
    }
}

private struct WidthProbeMetric: DistanceMetric {
    typealias Scalar = Float
    let name = "width probe"

    func distance<V: VectorProtocol>(_ a: V, _ b: V) -> Float where V.Scalar == Float {
        FileHandle.standardError.write(Data("WIDTH_WITNESS \(a.scalarCount) \(b.scalarCount)\n".utf8))
        return 7
    }
}

private struct WidthCollection: VectorCollection {
    let values: [DynamicVector]
    var count: Int { values.count }
    var dimension: Int { values.first?.scalarCount ?? 0 }
    var allIDs: [Int] { Array(values.indices) }
    func vector(for id: Int) -> DynamicVector? { values.indices.contains(id) ? values[id] : nil }
}

private struct NilBaseVector: VectorProtocol {
    var storage: [Float] = []
    var scalarCount: Int { storage.count }
    init() {}
    init(_ values: [Float]) { storage = values }
    init(repeating value: Float) { storage = [value] }
    func toArray() -> [Float] { storage }
    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        if storage.isEmpty { return try body(UnsafeBufferPointer(start: nil, count: 0)) }
        return try storage.withUnsafeBufferPointer(body)
    }
    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Float>) throws -> R) rethrows -> R {
        try storage.withUnsafeMutableBufferPointer { try body($0) }
    }
}
