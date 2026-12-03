"""CPU-only reference vectors for the training-free Hy4 residual update."""
import struct
import unittest


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def to_bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if bits & 0x7FFFFFFF > 0x7F800000:
        return (bits >> 16) | 0x40
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def from_bf16(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def damp(before, after, strength):
    if strength == 0:
        return before
    if strength == 1:
        return after
    strength = f32(strength)
    result = []
    for x_bits, y_bits in zip(before, after, strict=True):
        x, y = from_bf16(x_bits), from_bf16(y_bits)
        result.append(to_bf16(f32(x + f32(strength * f32(y - x)))))
    return result


def run_scalar(passes, strength, mode, engram):
    """Two toy core layers. Engram adds 4 at entry, then layers compute 2*x and x+2."""
    x = [0x3F80]  # 1
    engram_calls = 0
    cache_updates = []

    def apply_engram(bits):
        nonlocal engram_calls
        engram_calls += 1
        return [to_bf16(from_bf16(bits[0]) + 4)]

    def layer(bits, i, p):
        cache_updates.append((i, p))
        value = from_bf16(bits[0])
        return [to_bf16(value * 2 if i == 0 else value + 2)]

    if mode == "block":
        for p in range(passes):
            entry = x
            if p == 0 or engram == "every":
                x = apply_engram(x)
            x = layer(layer(x, 0, p), 1, p)
            if p:
                x = damp(entry, x, strength)
    else:
        for i in range(2):
            for p in range(passes):
                entry = x
                if i == 0 and (p == 0 or engram == "every"):
                    x = apply_engram(x)
                x = layer(x, i, p)
                if p:
                    x = damp(entry, x, strength)
    return x, engram_calls, cache_updates


class LoopMath(unittest.TestCase):
    def test_wide_stream(self):
        before = [0x3F80, 0xC080, 0x4120, 0xBF80] * 3072
        after = [0x4040, 0x4000, 0x40C0, 0xBF80] * 3072
        self.assertEqual(damp(before, after, 0.25),
                         [0x3FC0, 0xC020, 0x4110, 0xBF80] * 3072)

    def test_round_to_even(self):
        self.assertEqual(damp([0x3F80, 0x3F81], [0x3F81, 0x3F82], 0.5),
                         [0x3F80, 0x3F82])

    def test_endpoints_copy_bits(self):
        before = [0x8000, 0x7FC1, 0x0080]
        after = [0x0000, 0x7F80, 0x8000]
        self.assertEqual(damp(before, after, 0), before)
        self.assertEqual(damp(before, after, 1), after)

    def test_one_pass(self):
        for mode in ("block", "layer"):
            self.assertEqual(run_scalar(1, 0, mode, "anchor"),
                             ([0x4140], 1, [(0, 0), (1, 0)]))  # 12

    def test_block_repeat(self):
        self.assertEqual(run_scalar(2, 0.5, "block", "anchor"),
                         ([0x4198], 1, [(0, 0), (1, 0), (0, 1), (1, 1)]))  # 19

    def test_layer_repeat(self):
        self.assertEqual(run_scalar(2, 0.5, "layer", "anchor"),
                         ([0x4190], 1, [(0, 0), (0, 1), (1, 0), (1, 1)]))  # 18

    def test_every_pass_reapplies_engram(self):
        self.assertEqual(run_scalar(3, 0.5, "block", "every"),
                         ([0x421E], 3,
                          [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]))  # 39.5

    def test_zero_damping_keeps_residual_and_advances_pass_caches(self):
        self.assertEqual(run_scalar(2, 0, "block", "pass0"),
                         ([0x4140], 1, [(0, 0), (1, 0), (0, 1), (1, 1)]))


if __name__ == "__main__":
    unittest.main()
