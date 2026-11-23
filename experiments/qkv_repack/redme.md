# QKV row repack integration

Unzip `lewm_qkv_repack_aie4ml.zip` at the root of your AIE4ML checkout. The
archive contains only new files; it deliberately does not replace either
registry `__init__.py` because those may also register your dynamic-affine work.

1. Add `qkv_repack` to the import list in
   `src/aie4ml/frontends/onnx/handlers/__init__.py`.
2. Add `qkv_repack` to the import list and `__all__` in
   `src/aie4ml/op_impls/families/__init__.py`.
3. Immediately after the QKV projection's existing final Q/DQ, build the AIE
   repack node. Feed its output to both QK and P@V:

   ```python
   from aie4ml.onnx_ops.qkv_repack import build_qkv_repack_onnx

   qkv_for_attention = build_qkv_repack_onnx(
       nodes, value_infos, src=qkv_out, dst='qkv_repacked',
       prefix='qkv', candidates=4,
   )
   # QK builder: src=qkv_for_attention
   # P@V builder: qkv_src=qkv_for_attention
   ```

   The builder does not add a Q/DQ: it preserves the QKV int8 codes and scale.
   `value_infos` is the list passed as `value_info=` to `helper.make_graph`.
   The model must import `helper.make_operatorsetid('lewm', 1)`. Keep the
   standard-ONNX reference graph without this custom node, because ONNX
   Runtime cannot execute it.

4. Use the same QKV dense layout you verified at 12 rows. The directive key
   is the ONNX MatMul node name (`qkv` in the example, `qkv_qkv0` in your
   earlier standalone experiment):

   ```python
   'LayerDirectives': {'qkv': {
       'microtiling': {'microtile_m': 2, 'microtile_k': 8, 'microtile_n': 8},
       'parallelism': {'cas_num': 8, 'cas_length': 6},
   }}
   ```

To test only dense → repack → attention before compiling the full layer:

```bash
uv run python -m experiments.qkv_repack.test_qkv_repack --write
uv run python -m experiments.qkv_repack.test_qkv_repack --boundary repack --x86
uv run python -m experiments.qkv_repack.test_qkv_repack --x86
uv run python -m experiments.qkv_repack.test_qkv_repack --aie
```

The standalone `write()` test in the source snapshot found 63 tiles: 48 QKV,
3 repack, and 4 each QK/softmax/P@V. The x86/AIE commands require the Vitis
installation in your environment and have not been run in the snapshot.