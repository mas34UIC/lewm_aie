"""Run with python -m unittest experiments.kv_cache.test_reference -v."""

import unittest

import numpy as np

from .reference import (
    BIAS_EXP, BIAS_LIMIT, CachedAttention, HEADS, HEAD_DIM, QKV_COLS,
    quantize_relative_bias, round_shift, window_reference,
)


class CacheContractTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(731)
        # Head- and distance-dependent nonzero biases catch reversed indexing.
        self.bias = quantize_relative_bias(self.rng.normal(0, 0.3, (16, 3)))

    def sequence(self, length=9):
        return self.rng.integers(-48, 49, (4, length, QKV_COLS), dtype=np.int8)

    def assert_trace(self, actual, expected):
        self.assertEqual(actual.valid_keys, expected.valid_keys)
        for field in ('values', 'scores', 'probabilities'):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))

    def test_parallel_prefill_equals_sequential_warmup(self):
        for length in (1, 2, 3):
            with self.subTest(length=length):
                sequence = self.sequence(length)
                engine = CachedAttention(self.bias)
                engine.reset(0)
                for t, expected in enumerate(window_reference(sequence, self.bias)):
                    self.assert_trace(engine.step(sequence[:, t]), expected)

    def test_decode_eviction_and_cache_codes(self):
        sequence = self.sequence(19)
        engine = CachedAttention(self.bias)
        engine.reset(0)
        for t, expected in enumerate(window_reference(sequence, self.bias)):
            self.assert_trace(engine.step(sequence[:, t]), expected)
            cache = engine.inspect(0)
            count = min(t + 1, 2)
            self.assertEqual((cache.length, cache.steps), (count, t + 1))
            for chunk, stored in ((1, cache.keys), (2, cache.values)):
                wanted = sequence[:, t + 1 - count:t + 1, chunk * 1024:(chunk + 1) * 1024]
                wanted = wanted.reshape(4, count, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
                np.testing.assert_array_equal(stored[:, :, :count], wanted)
                self.assertFalse(stored[:, :, count:].any())

    def test_interleaved_groups_match_independent_execution(self):
        sequences = [self.sequence(7), self.sequence(5), self.sequence(8)]
        expected = [window_reference(seq, self.bias) for seq in sequences]
        engine = CachedAttention(self.bias, groups=3)
        for group in range(3):
            engine.reset(group)
        progress = [0, 0, 0]
        while any(progress[g] < sequences[g].shape[1] for g in range(3)):
            available = [g for g in range(3) if progress[g] < sequences[g].shape[1]]
            group = int(self.rng.choice(available))
            t = progress[group]
            self.assert_trace(engine.step(sequences[group][:, t], group=group), expected[group][t])
            progress[group] += 1

    def test_reset_is_local_and_reused_group_matches_fresh_engine(self):
        engine = CachedAttention(self.bias, groups=2)
        for g in (0, 1):
            engine.reset(g)
            for token in self.sequence(4).transpose(1, 0, 2):
                engine.step(token, group=g)
        other = engine.inspect(1)
        engine.reset(0)
        np.testing.assert_array_equal(engine.inspect(1).keys, other.keys)
        np.testing.assert_array_equal(engine.inspect(1).values, other.values)
        self.assertEqual(engine.inspect(1).steps, other.steps)
        reset = engine.inspect(0)
        self.assertEqual((reset.length, reset.steps), (0, 0))
        self.assertFalse(reset.keys.any() or reset.values.any())
        fresh = CachedAttention(self.bias)
        fresh.reset(0)
        for token in self.sequence(5).transpose(1, 0, 2):
            self.assert_trace(engine.step(token), fresh.step(token))

    def test_lanes_heads_and_layer_instances_are_isolated(self):
        sequence = self.sequence(6)
        perturbed = sequence.copy()
        # Change only lane 2/head 7, in each of Q/K/V.
        for chunk in range(3):
            offset = chunk * 1024 + 7 * 64
            perturbed[2, :, offset:offset + 64] = 23
        original, changed = CachedAttention(self.bias), CachedAttention(self.bias)
        original.reset(0)
        changed.reset(0)
        for t in range(6):
            a = original.step(sequence[:, t]).values.reshape(4, 16, 64)
            b = changed.step(perturbed[:, t]).values.reshape(4, 16, 64)
            mask = np.ones((4, 16), dtype=bool)
            mask[2, 7] = False
            np.testing.assert_array_equal(a[mask], b[mask])
        saved = original.inspect(0)
        changed.reset(0)
        np.testing.assert_array_equal(original.inspect(0).keys, saved.keys)

    def test_bias_distance_order_and_mask(self):
        bias = np.tile(np.array([128, 256, 384], np.int32), (16, 1))
        engine = CachedAttention(bias)
        engine.reset(0)
        token = np.zeros((4, QKV_COLS), np.int8)
        for scores in ([1, 0, 0], [2, 1, 0], [3, 2, 1], [3, 2, 1]):
            result = engine.step(token)
            np.testing.assert_array_equal(result.scores, np.broadcast_to(scores, (4, 16, 3)))
            self.assertFalse(result.probabilities[:, :, result.valid_keys:].any())
        # An invalid zero placeholder must not beat a valid negative score.
        negative = CachedAttention(np.full((16, 3), -4096, np.int32))
        negative.reset(0)
        result = negative.step(token)
        np.testing.assert_array_equal(result.probabilities, np.broadcast_to([255, 0, 0], (4, 16, 3)))

    def test_bias_is_added_before_the_only_score_rounding(self):
        engine = CachedAttention(np.full((16, 3), 64, np.int32))
        engine.reset(0)
        token = np.zeros((4, QKV_COLS), np.int8)
        token[:, :2048] = 1  # dot=64; bias=64. Together >>7 = 1, separately would be 0.
        self.assertTrue(np.all(engine.step(token).scores[:, :, 0] == 1))

    def test_signed_ties_saturation_and_probability_contract(self):
        np.testing.assert_array_equal(round_shift(np.array([-320, -192, -64, 64, 192, 320]), 7),
                                      [-2, -2, 0, 0, 2, 2])
        engine = CachedAttention(np.zeros((16, 3), np.int32))
        engine.reset(0)
        token = np.full((4, QKV_COLS), 127, np.int8)
        result = engine.step(token)
        self.assertTrue(np.all(result.scores[:, :, 0] == 127))
        self.assertTrue(np.all(result.probabilities[:, :, 0] == 255))
        token[:, 1024:2048] = -128
        result = engine.step(token)
        self.assertTrue(np.all(result.scores[:, :, 1] == -128))
        self.assertTrue(np.all(result.probabilities[:, :, 1] == 0))
        equal = CachedAttention(np.zeros((16, 3), np.int32))
        equal.reset(0)
        token.fill(0)
        for expected in ([255, 0, 0], [128, 128, 0], [85, 85, 85]):
            np.testing.assert_array_equal(equal.step(token).probabilities,
                                          np.broadcast_to(expected, (4, 16, 3)))

    def test_probability_value_rounds_once_after_sum(self):
        engine = CachedAttention(np.zeros((16, 3), np.int32))
        engine.reset(0)
        token = np.zeros((4, QKV_COLS), np.int8)
        token[:, 2048:] = 1
        engine.step(token)
        # Two equal probabilities: (.5 * 1) + (.5 * 1) = 1, not 0 + 0.
        self.assertTrue(np.all(engine.step(token).values == 1))

    def test_inputs_and_inspection_do_not_alias_state(self):
        token = self.sequence(1)[:, 0].copy()
        engine = CachedAttention(self.bias)
        engine.reset(0)
        engine.step(token)
        saved = engine.inspect(0)
        token.fill(0)
        view = engine.inspect(0)
        view.keys.fill(0)
        np.testing.assert_array_equal(engine.inspect(0).keys, saved.keys)

    def test_validation_rejects_bad_inputs_without_mutation(self):
        engine = CachedAttention(self.bias)
        token = self.sequence(1)[:, 0]
        with self.assertRaises(ValueError):
            engine.step(token)
        engine.reset(0)
        for invalid in (token.astype(np.float32), token[:, :-1], token[:3]):
            with self.assertRaises(ValueError):
                engine.step(invalid)
        for group in (-1, 1, True):
            with self.assertRaises(ValueError):
                engine.reset(group)
        self.assertEqual(engine.inspect(0).steps, 0)
        for invalid in (np.zeros((3, 16)), np.full((16, 3), np.nan), np.full((16, 3), 1e20)):
            with self.assertRaises(ValueError):
                quantize_relative_bias(invalid)
        with self.assertRaises(ValueError):
            CachedAttention(np.full((16, 3), BIAS_LIMIT + 1, np.int32))
        half_codes = np.tile([0.5, 1.5, -1.5], (16, 1))
        np.testing.assert_array_equal(quantize_relative_bias(half_codes * 2.0**BIAS_EXP),
                                      np.tile([0, 2, -2], (16, 1)))


if __name__ == '__main__':
    unittest.main()
