import Testing
import VectorCore

@Suite
struct VectorMathPairwiseTests {
    @Test func singletonDiagonals() {
        func check(_ vector: Vector<Dim2>, expected: Float, metric: (Vector<Dim2>, Vector<Dim2>) -> Float) {
            #expect(metric(vector, vector).bitPattern == expected.bitPattern)
            var calls = 0
            let matrix = VectorMath.pairwiseDistances([vector]) { a, b in
                calls += 1
                return metric(a, b)
            }
            #expect(calls == 0)
            #expect(matrix.map { $0.map(\.isZero) } == [[true]])
        }

        check(Vector(x: 0, y: 0), expected: 1, metric: CosineDistance().distance)
        check(Vector(x: 1, y: 0), expected: -1, metric: DotProductDistance().distance)
    }

    @Test func mirrorsUpperTriangle() {
        let vectors = [3, 1, 2].map { Vector<Dim2>(x: Float($0), y: 0) }
        var calls: [Int] = []
        let matrix = VectorMath.pairwiseDistances(vectors) { a, b in
            let pair = 10 * Int(a[0]) + Int(b[0])
            calls.append(pair)
            return Float(pair)
        }
        #expect(calls.sorted() == [12, 31, 32])
        let expected: [[Float]] = [[0, 31, 32], [31, 0, 12], [32, 12, 0]]
        #expect(matrix.map { $0.map(\.bitPattern) } == expected.map { $0.map(\.bitPattern) })
    }
}
