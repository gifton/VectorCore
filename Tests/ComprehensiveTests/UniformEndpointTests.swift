import Testing
@testable import VectorCore

@Suite
struct UniformEndpointTests {
    // Invert the SplitMix64 mixer for zero and all ones, then subtract the state increment.
    private let low: UInt64 = 0x61C8_8646_80B5_83EB
    private let high: UInt64 = 0x3162_8AF6_7B21_31AB

    @Test func splitMixEndpoints() {
        func check(_ seed: UInt64, word: UInt64, bits: UInt64) {
            var raw = SplitMix64(state: seed)
            var stream = raw
            let first = raw.next()
            let value = stream.nextUniform()
            #expect(first == word)
            #expect(value.bitPattern == bits)
        }
        check(low, word: 0, bits: 0x3C90_0000_0000_0000) // 2⁻⁵⁴
        check(high, word: .max, bits: 0x3FF0_0000_0000_0000) // 1
    }

    @Test func gaussianPairRadii() {
        // The private first draw controls the Box–Muller radius. The angle cancels in x² + y².
        var bottom = GaussianSource(seed: low)
        let x = Double(bottom.next())
        let y = Double(bottom.next())
        // −2 ln(2⁻⁵⁴) = 108 ln 2. Allow for rounding both components to Float.
        #expect(abs(x * x + y * y - 74.85989550047409) < 2e-5)

        var top = GaussianSource(seed: high)
        let first = top.next()
        let spare = top.next()
        #expect(first.isZero && spare.isZero)
    }
}
