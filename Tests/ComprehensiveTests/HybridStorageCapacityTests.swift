import Foundation
import Testing
import VectorCore
import VectorCoreTestSupport

@Suite struct HybridStorageCapacityTests {
    @Test func validCapacities() throws {
        try checkBoundaries()
    }

    private func checkBoundaries() throws {
        #expect(HybridStorage<Float>().count == 0)
        #expect(DynamicVector().scalarCount == 0)
        #expect(DynamicVector(repeating: 7).scalarCount == 0)
        for count in [0, 15, 16, 17] {
            let storage = HybridStorage<Float>(capacity: count, repeating: 7)
            #expect(storage.isInline == (count <= 16))
            let matched = try DynamicVector(dimension: count, storage: storage)
            #expect(matched.toArray() == Array(repeating: 7, count: count))
            #expect(DynamicVector(dimension: count).toArray() == Array(repeating: 0, count: count))
            #expect(DynamicVector(dimension: count, repeating: 7).toArray() == matched.toArray())
        }
        for count in [0, 7, 8, 9] {
            let storage = HybridStorage<Double>(capacity: count, repeating: 7)
            #expect(storage.isInline == (count <= 8))
            let values = storage.withUnsafeBufferPointer { Array($0) }
            #expect(values == Array(repeating: 7, count: count))
        }
    }

    @Test func mismatchedStorageThrows() throws {
        let storage = HybridStorage<Float>(capacity: 1)
        for requested in [-1, 2] {
            do {
                _ = try DynamicVector(dimension: requested, storage: storage)
                Issue.record("Accepted dimension \(requested) for one element")
            } catch let error as VectorError {
                #expect(error.kind == .dimensionMismatch)
                #expect(error.context.additionalInfo["expected_dimension"] == String(requested))
                #expect(error.context.additionalInfo["actual_dimension"] == "1")
            }
        }
    }

    private static let selector = "HybridStorageCapacityTests/capacityChild"

    @Test func capacityChild() throws {
        let env = ProcessInfo.processInfo.environment
        guard env[childProbeMarkerKey] == Self.selector, let id = env["HYBRID_CAPACITY_CHILD"] else { return }
        trapStage("TRAP_BEFORE \(id)")
        switch id {
        case "valid": try checkBoundaries()
        case "float": _ = HybridStorage<Float>(capacity: -1)
        case "double": _ = HybridStorage<Double>(capacity: Int.min)
        case "matching":
            let storage = HybridStorage<Float>(capacity: -1)
            trapStage("NEGATIVE_STORAGE_RETURNED")
            _ = try DynamicVector(dimension: -1, storage: storage)
        case "repeating": _ = HybridStorage<Double>(capacity: -1, repeating: 7)
        case "defaultVector": _ = DynamicVector(dimension: -1)
        case "filledVector": _ = DynamicVector(dimension: -1, repeating: 7)
        default: Issue.record("Unknown capacity scenario \(id)")
        }
        trapStage("TRAP_RETURNED \(id)")
    }

    @Test(.enabled(if: childProbeProcessesSupported, "Requires macOS child-process isolation"))
    func rejectsBeforeUse() throws {
        let capture = ProcessInfo.processInfo.environment["TRAP_CAPTURE_DIRECTORY"]
        let directory = capture.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? FileManager.default.temporaryDirectory
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // Require plain construction to trap before attempting any initializer that calls fill.
        for id in ["valid", "float", "double", "matching", "repeating", "defaultVector", "filledVector"] {
            var env = ProcessInfo.processInfo.environment
            env["HYBRID_CAPACITY_CHILD"] = id
            env["SWIFT_BACKTRACE"] = "enable=no"
            let url = directory.appendingPathComponent("hybrid-\(id)-\(UUID()).log")
            try Data().write(to: url, options: .withoutOverwriting)
            defer { if capture == nil { try? FileManager.default.removeItem(at: url) } }
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            let run = try launchChildProbe(.swiftTesting(filter: Self.selector), environment: env, output: handle,
                                           deadline: ChildProbeBudget.standard.deadline, cleanup: ChildProbeBudget.standard.cleanup)
            let log = try String(contentsOf: url, encoding: .utf8)
            if capture != nil {
                print("Hybrid \(id) status=\(run.statusDescription) reason=\(run.reasonDescription) log=\(url.path)")
            }
            if id == "valid" {
                try #require(!run.timedOut && run.cleaned && run.terminationReason == .exit && run.terminationStatus == 0, "\(log)")
                try #require(log.contains("TRAP_BEFORE valid") && log.contains("TRAP_RETURNED valid"), "\(log)")
            } else {
                let failures = trapObservationFailures(run, output: log, id: id, diagnostic: "Capacity must be nonnegative",
                                                       forbidden: ["NEGATIVE_STORAGE_RETURNED"])
                try #require(failures.isEmpty, "\(id): \(failures)\n\(log)")
            }
        }
    }
}
