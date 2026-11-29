"""Reference-only prefix lifecycle on the unchanged integer attention contract."""
from dataclasses import dataclass
import numpy as np
from experiments.kv_cache.reference import CachedAttention


@dataclass(frozen=True)
class PrefixView:
    version: int
    keys: np.ndarray       # [16,2,64], oldest first, int8 at 2^-4
    values: np.ndarray
    length: int = 2
    steps: int = 2


class SharedPrefixAttention(CachedAttention):
    """One immutable shared snapshot per layer; ordered, synchronous commands.

    Save accepts exactly two tokens since reset, common across every lane.
    Restore replaces a group's history without a reset or attention evaluation.
    Positive int32 versions strictly increase on save; no wraparound. A replacement
    invalidates old restore requests but does not invalidate already active groups.
    No ONNX opcode or AIE descriptor encoding is specified by this Python API.
    """
    def __init__(self, bias_q, *, groups=2, batch=4):
        super().__init__(bias_q, groups=groups, batch=batch)
        self._prefix = None

    @staticmethod
    def _version(version):
        if type(version) is not int or not 1 <= version <= np.iinfo(np.int32).max:
            raise ValueError('prefix version must be a positive int32')

    def inspect_prefix(self):
        if self._prefix is None:
            raise ValueError('no saved prefix')
        p = self._prefix
        return PrefixView(p.version, p.keys.copy(), p.values.copy())

    def save_prefix(self, group, version):
        self._group(group)
        self._version(version)
        if self._prefix is not None and version <= self._prefix.version:
            raise ValueError('replacement version must increase')
        if not self._active[group] or self._steps[group] != 2 or self._length[group] != 2:
            raise ValueError('save requires exactly two tokens since reset or restore')
        k, v = self._keys[group], self._values[group]
        if not (np.all(k == k[:1]) and np.all(v == v[:1])):
            raise ValueError('prefix K/V must be common across candidate lanes')
        # Copy before publication; failed validation leaves existing state intact.
        keys, values = k[0].copy(), v[0].copy()
        keys.flags.writeable = values.flags.writeable = False
        self._prefix = PrefixView(version, keys, values)

    def restore_prefix(self, group, version):
        self._group(group)
        self._version(version)
        if self._prefix is None or version != self._prefix.version:
            raise ValueError('prefix version missing or stale')
        self._keys[group] = self._prefix.keys
        self._values[group] = self._prefix.values
        self._length[group] = self._steps[group] = 2
        self._active[group] = True
