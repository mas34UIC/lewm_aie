"""Reference gate: exact comparison with independent prefill and window oracle."""
import unittest
import numpy as np
from experiments.kv_cache.reference import CachedAttention, window_reference, quantize_relative_bias
from .reference import SharedPrefixAttention


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(872)
        self.bias = quantize_relative_bias(self.rng.normal(0, .2, (16, 3)))
        self.prefix = np.repeat(self.tokens(2)[:1], 4, axis=0)
        self.engine = SharedPrefixAttention(self.bias)
        self.prefill(self.engine, self.prefix)
        self.engine.save_prefix(0, 1)

    def tokens(self, n):
        return self.rng.integers(-40, 41, (4, n, 3072), dtype=np.int8)

    def prefill(self, engine, prefix, group=0):
        engine.reset(group)
        for token in prefix.transpose(1, 0, 2):
            engine.step(token, group=group)

    def trace_equal(self, a, b):
        self.assertEqual(a.valid_keys, b.valid_keys)
        for field in ('scores', 'probabilities', 'values'):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))

    def test_interleaved_groups_and_window_oracle(self):
        futures = [self.tokens(8), self.tokens(8)]
        oracles = [window_reference(np.concatenate((self.prefix, f), axis=1), self.bias) for f in futures]
        independent = [CachedAttention(self.bias) for _ in range(2)]
        for g in (0, 1):
            self.prefill(independent[g], self.prefix)
            self.engine.restore_prefix(g, 1)
        for t in range(8):
            for g in (1, 0):
                actual = self.engine.step(futures[g][:, t], group=g)
                self.trace_equal(actual, independent[g].step(futures[g][:, t]))
                self.trace_equal(actual, oracles[g][t+2])

    def test_repeated_restore_and_autoregressive_tokens(self):
        independent = CachedAttention(self.bias)
        for _ in range(3):
            self.engine.restore_prefix(1, 1)
            self.prefill(independent, self.prefix)
            token = self.tokens(1)[:, 0]
            for _ in range(8):
                a = self.engine.step(token, group=1)
                b = independent.step(token)
                self.trace_equal(a, b)
                # Synthetic feedback transform, not a LeWM projection/model claim.
                token = np.tile(a.values, (1, 3))

    def test_snapshot_copy_reset_and_group_isolation(self):
        self.engine.restore_prefix(1, 1)
        other = self.engine.inspect(1)
        snap = self.engine.inspect_prefix()
        snap.keys.fill(99)
        self.engine.step(self.tokens(1)[:, 0], group=0)
        self.engine.reset(0)
        np.testing.assert_array_equal(self.engine.inspect(1).keys, other.keys)
        np.testing.assert_array_equal(self.engine.inspect(1).values, other.values)
        self.assertEqual(self.engine.inspect(1).steps, 2)
        self.engine.restore_prefix(0, 1)
        np.testing.assert_array_equal(self.engine.inspect(0).keys, other.keys)
        self.assertEqual(self.engine.inspect_prefix().keys.nbytes + self.engine.inspect_prefix().values.nbytes, 4096)

    def test_replacement_preserves_active_group(self):
        self.engine.restore_prefix(1, 1)
        old = CachedAttention(self.bias); self.prefill(old, self.prefix)
        new = np.repeat(self.tokens(2)[:1], 4, axis=0)
        self.prefill(self.engine, new)
        self.engine.save_prefix(0, 2)
        token = self.tokens(1)[:, 0]
        self.trace_equal(self.engine.step(token, group=1), old.step(token))
        with self.assertRaises(ValueError): self.engine.restore_prefix(1, 1)
        self.engine.restore_prefix(1, 2)
        fresh = CachedAttention(self.bias); self.prefill(fresh, new)
        self.trace_equal(self.engine.step(token, group=1), fresh.step(token))

    def test_invalid_requests_do_not_mutate_state(self):
        blank = SharedPrefixAttention(self.bias)
        with self.assertRaises(ValueError): blank.restore_prefix(0, 1)
        for version in (0, -1, True, 1.0, 2**31, 2):
            before = self.engine.inspect(0)
            with self.assertRaises(ValueError): self.engine.restore_prefix(0, version)
            np.testing.assert_array_equal(self.engine.inspect(0).keys, before.keys)
        for version in (0, -1, True, 1.0, 2**31, 1):
            with self.assertRaises(ValueError): self.engine.save_prefix(0, version)
        for count in (0, 1, 3):
            self.prefill(self.engine, np.repeat(self.tokens(max(count, 1))[:1], 4, axis=0)[:, :count])
            with self.assertRaises(ValueError): self.engine.save_prefix(0, 2)
            self.assertEqual(self.engine.inspect_prefix().version, 1)
        self.prefill(self.engine, self.tokens(2))
        with self.assertRaises(ValueError): self.engine.save_prefix(0, 2)
        for g in (-1, 2, True):
            with self.assertRaises(ValueError): self.engine.restore_prefix(g, 1)
        self.assertEqual(self.engine.inspect_prefix().version, 1)


if __name__ == '__main__': unittest.main()
