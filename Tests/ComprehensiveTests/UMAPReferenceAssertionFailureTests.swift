import Foundation
import Testing

@Suite
struct UMAPReferenceAssertionFailureTests {
    private let one = Float(1).bitPattern

    @Test func outOfTolerance() {
        withKnownIssue {
            try UMAPReferenceAssertions.compare([2], words: [one], tolerance: 1e-6,
                                                caseID: "tolerance", exact: false, contextJSON: nil)
        }
    }

    @Test func oneULPIsAcceptedOnlyInToleranceMode() throws {
        let actual = [Float(1).nextUp]
        try UMAPReferenceAssertions.compare(actual, words: [one], tolerance: 1e-6,
                                            caseID: "ulp", exact: false, contextJSON: nil)
        withKnownIssue {
            try UMAPReferenceAssertions.compare(actual, words: [one], tolerance: 1e-6,
                                                caseID: "ulp", exact: true, contextJSON: nil)
        }
    }

    @Test func wrongShape() {
        withKnownIssue {
            try UMAPReferenceAssertions.compare([], words: [one], tolerance: 1e-6,
                                                caseID: "shape", exact: false, contextJSON: nil)
        }
    }

    @Test func nonfiniteCoordinate() {
        withKnownIssue {
            try UMAPReferenceAssertions.compare([.infinity], words: [one], tolerance: .infinity,
                                                caseID: "finite", exact: false, contextJSON: nil)
        }
    }

    @Test func missingOracleCase() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let fields: [String: Any] = ["runID": "test", "configuration": "debug", "profile": "fixture",
                                     "fixtureSHA256": "test", "directory": directory.path, "oracle": [:] as [String: [UInt32]]]
        let context = String(decoding: try JSONSerialization.data(withJSONObject: fields), as: UTF8.self)
        withKnownIssue {
            try UMAPReferenceAssertions.compare([1], words: [one], tolerance: 1e-6,
                                                caseID: "missing", exact: true, contextJSON: context)
        }
        let receipts = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        #expect(receipts.isEmpty)
    }
}
