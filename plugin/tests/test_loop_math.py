"""CPU-only reference vectors for the training-free Hy4 residual update."""
from pathlib import Path
import re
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


def read_schedules():
    schedules = {}
    fixture = Path(__file__).with_name("loop_schedule_cases.inc")
    for line in fixture.read_text().splitlines():
        if not line or line.startswith("//"):
            continue
        name, layer, pass_id, save, blend = re.fullmatch(
            r"LOOP_STEP\((\w+), (\d+), (\d+), ([01]), ([01])\)", line
        ).groups()
        schedules.setdefault(name, []).append(tuple(map(int, (layer, pass_id, save, blend))))
    return schedules


SCHEDULES = read_schedules()


def run_scalar(schedule, strength, engram, core_start=1, engram_at=1):
    """Two toy core layers compute 2*x and x+2. Engram adds 4 before its layer."""
    if engram == "anchor" and engram_at != core_start:
        raise ValueError("anchor requires Engram at the core entry")
    x = [0x3F80]  # 1
    engram_calls = 0
    cache_updates = []
    for layer, pass_id, save, blend in SCHEDULES[schedule]:
        i = layer - core_start
        if i not in (0, 1):
            continue
        if save:
            entry = x
        value = from_bf16(x[0])
        if layer == engram_at and (pass_id == 0 or engram == "every"):
            engram_calls += 1
            value += 4
        x = [to_bf16(value * 2 if i == 0 else value + 2)]
        cache_updates.append((i, pass_id))
        if blend:
            x = damp(entry, x, strength)
    return x, engram_calls, cache_updates


def run_routes(schedule, reuse):
    """Toy router and expert IDs for two tokens. Routing depends on the current input."""
    states = [0, 1]
    pass_zero = {}
    routed = {}
    router_calls = []
    for layer, pass_id, _, _ in SCHEDULES[schedule]:
        if layer not in (1, 2):
            continue
        if reuse and pass_id:
            ids, weights = pass_zero[layer]
        else:
            router_calls.append((layer, pass_id))
            ids = tuple((state + layer) % 4 for state in states)
            weights = tuple((state + layer + 1) / 16 for state in states)
            if pass_id == 0:
                pass_zero[layer] = ids, weights
        routed[layer, pass_id] = ids, weights
        states = [state + expert + 1 for state, expert in zip(states, ids, strict=True)]
    return routed, router_calls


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
        self.assertEqual(run_scalar("stock", 0, "anchor"),
                         ([0x4140], 1, [(0, 0), (1, 0)]))  # 12

    def test_block_repeat(self):
        self.assertEqual(run_scalar("block2", 0.5, "anchor"),
                         ([0x4198], 1, [(0, 0), (1, 0), (0, 1), (1, 1)]))  # 19

    def test_layer_repeat(self):
        self.assertEqual(run_scalar("layer2", 0.5, "anchor"),
                         ([0x4190], 1, [(0, 0), (0, 1), (1, 0), (1, 1)]))  # 18

    def test_every_pass_reapplies_engram(self):
        self.assertEqual(run_scalar("block3", 0.5, "every"),
                         ([0x421E], 3,
                          [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]))  # 39.5

    def test_zero_damping_keeps_residual_and_advances_pass_caches(self):
        self.assertEqual(run_scalar("block2", 0, "anchor"),
                         ([0x4140], 1, [(0, 0), (1, 0), (0, 1), (1, 1)]))

    def test_interior_engram(self):
        self.assertEqual(run_scalar("interior", 0.5, "pass0", 2, 3)[:2], ([0x4150], 1))
        self.assertEqual(run_scalar("interior", 0.5, "every", 2, 3)[:2], ([0x4170], 2))
        with self.assertRaises(ValueError):
            run_scalar("interior", 0.5, "anchor", 2, 3)

    def test_route_reuse(self):
        replayed, replay_calls = run_routes("block3", reuse=True)
        fresh, fresh_calls = run_routes("block3", reuse=False)
        self.assertEqual(replay_calls, [(1, 0), (2, 0)])
        self.assertEqual(fresh_calls, [(1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2)])
        self.assertEqual(replayed[1, 0], ((1, 2), (0.125, 0.1875)))
        self.assertEqual(replayed[2, 0], ((0, 2), (0.3125, 0.4375)))
        for layer in (1, 2):
            for pass_id in (1, 2):
                self.assertEqual(replayed[layer, pass_id], replayed[layer, 0])
            self.assertNotEqual(fresh[layer, 1], replayed[layer, 1])


if __name__ == "__main__":
    unittest.main()
