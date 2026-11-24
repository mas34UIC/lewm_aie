"""Executable integer contract for one layer's cached attention boundary.

No ONNX lowering, simulator, weights, or model imports. QKV is supplied after
projection/quantization. See README.md for layouts, scales, and state lifetime.
"""

from dataclasses import dataclass
import math

import numpy as np

HEADS, HEAD_DIM, CONTEXT = 16, 64, 3
FEATURES = HEADS * HEAD_DIM
QKV_COLS = 3 * FEATURES
QKV_EXP = SCORE_EXP = OUTPUT_EXP = -4
BIAS_EXP = 2 * QKV_EXP - 3  # -11: dot-product scale after attention's /8
SCORE_SHIFT = SCORE_EXP - BIAS_EXP  # 7
VALUE_SHIFT = OUTPUT_EXP - (QKV_EXP - 8)  # 8
EXP_LUT = np.array([round(32768 * math.exp(-gap * 2.0**SCORE_EXP))
                    for gap in range(256)], dtype=np.int64)
# Leave room for the largest signed-int8, 64-channel dot product in int32.
BIAS_LIMIT = np.iinfo(np.int32).max - HEAD_DIM * 128 * 128


def _codes(value, shape, dtype, name):
    value = np.asarray(value)
    if value.shape != shape or value.dtype != np.dtype(dtype):
        raise ValueError(f'{name}: expected {shape} {np.dtype(dtype)}, got {value.shape} {value.dtype}')
    return value


def quantize_relative_bias(bias):
    """[head, distance=0,1,2] real bias -> int32 at 2^-11, ties to even."""
    bias = np.asarray(bias, dtype=np.float64)
    if bias.shape != (HEADS, CONTEXT) or not np.all(np.isfinite(bias)):
        raise ValueError('relative bias must be finite with shape [16,3]')
    scaled = np.rint(bias / 2.0**BIAS_EXP)
    if np.any(np.abs(scaled) > BIAS_LIMIT):
        raise ValueError('relative bias plus a QK dot product must fit int32')
    return scaled.astype(np.int32)


def round_shift(values, shift):
    """Exact signed nearest-even division by 2**shift (no floating arithmetic)."""
    values = np.asarray(values, dtype=np.int64)
    quotient, remainder = np.divmod(values, 1 << shift)
    twice = remainder * 2
    return quotient + ((twice > (1 << shift)) | ((twice == (1 << shift)) & (quotient % 2 != 0)))


@dataclass
class AttentionStep:
    values: np.ndarray          # [B,1024], int8
    scores: np.ndarray          # [B,16,3], int8; invalid slots are zero placeholders
    probabilities: np.ndarray   # [B,16,3], uint8; invalid slots must be zero
    valid_keys: int             # valid slots are [0:valid_keys], oldest first


@dataclass
class CacheView:
    keys: np.ndarray            # [B,16,2,64], int8, copy for inspection
    values: np.ndarray          # same layout
    length: int                # common to all lanes in this group
    steps: int


class CachedAttention:
    """One layer, fixed candidate lanes, independently resettable group slots.

    Call reset(group) before first use and before assigning new candidates to a
    slot. A step consumes exactly one new token per lane. Calls are ordered;
    asynchronous scheduling and stale-request detection are outside this model.
    """

    def __init__(self, bias_q, *, groups=1, batch=4):
        if type(groups) is not int or groups < 1 or type(batch) is not int or batch < 1:
            raise ValueError('groups and batch must be positive integers')
        self.bias = _codes(bias_q, (HEADS, CONTEXT), np.int32, 'bias_q').copy()
        if np.any(np.abs(self.bias.astype(np.int64)) > BIAS_LIMIT):
            raise ValueError('relative bias plus a QK dot product must fit int32')
        self.batch, self.groups = batch, groups
        shape = (groups, batch, HEADS, CONTEXT - 1, HEAD_DIM)
        self._keys = np.zeros(shape, dtype=np.int8)
        self._values = np.zeros(shape, dtype=np.int8)
        self._length = np.zeros(groups, dtype=np.int64)
        self._steps = np.zeros(groups, dtype=np.int64)
        self._active = np.zeros(groups, dtype=bool)

    def _group(self, group):
        if type(group) is not int or not 0 <= group < self.groups:
            raise ValueError(f'group must be an integer in [0,{self.groups})')

    def reset(self, group):
        """Discard one group's state; other groups and layer instances are untouched."""
        self._group(group)
        self._keys[group].fill(0)
        self._values[group].fill(0)
        self._length[group] = self._steps[group] = 0
        self._active[group] = True

    def inspect(self, group):
        self._group(group)
        return CacheView(self._keys[group].copy(), self._values[group].copy(),
                         int(self._length[group]), int(self._steps[group]))

    def step(self, qkv_q, *, group=0):
        self._group(group)
        qkv = _codes(qkv_q, (self.batch, QKV_COLS), np.int8, 'qkv_q')
        if not self._active[group]:
            raise ValueError('reset the group before its first token')
        q, k, v = [a.reshape(self.batch, HEADS, HEAD_DIM) for a in np.split(qkv, 3, axis=-1)]
        length = int(self._length[group])
        keys = np.concatenate((self._keys[group, :, :, :length], k[:, :, None]), axis=2)
        values = np.concatenate((self._values[group, :, :, :length], v[:, :, None]), axis=2)
        valid = length + 1
        dots = np.sum(q.astype(np.int64)[:, :, None] * keys.astype(np.int64), axis=-1)
        bias = self.bias[:, np.arange(valid - 1, -1, -1)].astype(np.int64)
        score = np.clip(round_shift(dots + bias, SCORE_SHIFT), -128, 127).astype(np.int8)
        scores = np.zeros((self.batch, HEADS, CONTEXT), dtype=np.int8)
        probabilities = np.zeros_like(scores, dtype=np.uint8)
        scores[:, :, :valid] = score
        for lane in range(self.batch):
            for head in range(HEADS):
                row = score[lane, head].astype(np.int64)
                weights = EXP_LUT[row.max() - row]
                denominator = int(weights.sum())
                for key, weight in enumerate(weights):
                    code, remainder = divmod(int(weight) * 256, denominator)
                    if 2 * remainder > denominator or (2 * remainder == denominator and code % 2):
                        code += 1
                    probabilities[lane, head, key] = min(code, 255)
        accum = np.sum(probabilities[:, :, :valid, None].astype(np.int64)
                       * values.astype(np.int64), axis=2)
        output = np.clip(round_shift(accum, VALUE_SHIFT), -128, 127).astype(np.int8)
        # Commit after all output calculations; never overwrite a key before it is read.
        keep = min(valid, CONTEXT - 1)
        self._keys[group].fill(0)
        self._values[group].fill(0)
        self._keys[group, :, :, :keep] = keys[:, :, -keep:]
        self._values[group, :, :, :keep] = values[:, :, -keep:]
        self._length[group] = keep
        self._steps[group] += 1
        return AttentionStep(output.reshape(self.batch, FEATURES), scores, probabilities, valid)


def window_reference(qkv_sequence, bias_q):
    """Independent batched QK oracle, with no mutable cache.

    Input [B,T,3072] contains already-projected codes for a single layer.
    For T<=3 this is parallel causal prefill. Longer sequences select each
    query's most recent three projected K/V rows, without reprojecting tokens.
    Returns one fixed-shape trace per time step.
    """
    sequence = np.asarray(qkv_sequence)
    if sequence.ndim != 3 or sequence.shape[1] < 1:
        raise ValueError('expected nonempty [B,T,3072] sequence')
    batch, time, _ = sequence.shape
    sequence = _codes(sequence, (batch, time, QKV_COLS), np.int8, 'qkv_sequence')
    bias = _codes(bias_q, (HEADS, CONTEXT), np.int32, 'bias_q')
    if np.any(np.abs(bias.astype(np.int64)) > BIAS_LIMIT):
        raise ValueError('relative bias plus a QK dot product must fit int32')
    q, k, v = [a.reshape(batch, time, HEADS, HEAD_DIM).transpose(0, 2, 1, 3).astype(np.int64)
               for a in np.split(sequence, 3, axis=-1)]
    all_dots = q @ k.swapaxes(-1, -2)
    traces = []
    for t in range(time):
        start = max(0, t - CONTEXT + 1)
        valid = t - start + 1
        raw = all_dots[:, :, t, start:t + 1] + bias[:, np.arange(valid - 1, -1, -1)]
        score = np.clip(np.rint(raw.astype(np.float64) / 128), -128, 127).astype(np.int8)
        gaps = score.max(axis=-1, keepdims=True).astype(np.int64) - score.astype(np.int64)
        weights = EXP_LUT[gaps]
        probability = np.clip(np.rint(weights * 256.0 / weights.sum(axis=-1, keepdims=True)),
                              0, 255).astype(np.uint8)
        accum = np.sum(probability.astype(np.int64)[..., None] * v[:, :, start:t + 1], axis=2)
        output = np.clip(np.rint(accum / 256.0), -128, 127).astype(np.int8)
        scores = np.zeros((batch, HEADS, CONTEXT), dtype=np.int8)
        probabilities = np.zeros_like(scores, dtype=np.uint8)
        scores[:, :, :valid], probabilities[:, :, :valid] = score, probability
        traces.append(AttentionStep(output.reshape(batch, FEATURES), scores, probabilities, valid))
    return traces
