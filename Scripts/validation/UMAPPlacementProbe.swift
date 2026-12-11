// External Release consumer used by observe_umap_placement.py. No @testable APIs.
import Dispatch
import Foundation
import VectorCore

struct Request: Decodable {
    let references: [[Float]]
    let queries: [[Float]]
    let coordinates: [Float]
    let dimensions: Int
    let neighbors: Int
    let metric: String
    let route: String?
    let samples: Int?
}

struct Observation: Encodable {
    let coordinates: [Float]
    let words: [UInt32]
    let suppliedWords: [UInt32]
    let rowOffsets: [Int]
    let indices: [Int32]
    let distances: [Double]
    let distanceWords: [UInt64]
    let milliseconds: [Double]
    let thermalBefore: Int
    let thermalAfter: Int
}

if CommandLine.arguments.dropFirst() == ["--revision"] {
    print(placementBuildRevision)
    exit(0)
}

let request = try JSONDecoder().decode(Request.self, from: FileHandle.standardInput.readDataToEndOfFile())
let references = request.references.map(DynamicVector.init)
let queries = request.queries.map(DynamicVector.init)
let metric: KNNGraph.Metric
switch request.metric {
case "cosine": metric = .cosine
case "euclidean": metric = .euclidean
default:
    FileHandle.standardError.write(Data("Unknown placement metric: \(request.metric)\n".utf8))
    exit(2)
}
let config = UMAPPlacementConfig(neighbors: request.neighbors, metric: metric)
let graph = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references,
    neighbors: config.neighbors, metric: config.metric)
func place(supplied: Bool) throws -> UMAPResult {
    try Operations.umapPlacementStart(queries, referenceVectors: references,
        referenceCoordinates: request.coordinates, dimensions: request.dimensions,
        graph: supplied ? graph : nil, config: config)
}

let thermalBefore = ProcessInfo.processInfo.thermalState.rawValue
var milliseconds: [Double] = []
var result: UMAPResult
var suppliedWords: [UInt32] = []
if let samples = request.samples, samples > 0 {
    let supplied = request.route == "supplied"
    _ = try place(supplied: supplied)
    result = try place(supplied: supplied)
    let expected = result.coordinates.map(\.bitPattern)
    for _ in 0..<samples {
        let start = DispatchTime.now().uptimeNanoseconds
        result = try place(supplied: supplied)
        let end = DispatchTime.now().uptimeNanoseconds
        milliseconds.append(Double(end - start) / 1_000_000)
        precondition(result.coordinates.map(\.bitPattern) == expected)
    }
} else {
    result = try place(supplied: false)
    suppliedWords = try place(supplied: true).coordinates.map(\.bitPattern)
    precondition(result.coordinates.map(\.bitPattern) == suppliedWords)
}
let observation = Observation(coordinates: result.coordinates, words: result.coordinates.map(\.bitPattern),
    suppliedWords: suppliedWords, rowOffsets: graph.rowOffsets, indices: graph.neighborIndices,
    distances: graph.distances, distanceWords: graph.distances.map(\.bitPattern), milliseconds: milliseconds,
    thermalBefore: thermalBefore, thermalAfter: ProcessInfo.processInfo.thermalState.rawValue)
let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
FileHandle.standardOutput.write(try encoder.encode(observation))
