LeWM causal attention value product (P @ V)

Extract into the aie4ml checkout with the existing custom qk_scores and causal_softmax operations. The two registration modules are deliberately NOT overwritten by this bundle, since your checkout also contains other custom registrations. Add `value_product` to the imports in:
  src/aie4ml/frontends/onnx/handlers/__init__.py
  src/aie4ml/op_impls/families/__init__.py
Also add `value_product` to the latter file's __all__ list. These changes are already applied in the accompanying working checkout.

Check numerics and graph import:
  python -m experiments.value_product.test_value_product --candidates 1 4 --chain
Emit standalone and chained projects:
  python -m experiments.value_product.test_value_product --candidates 4 --chain --write
On your machine with Vitis, compile and run simulators:
  python -m experiments.value_product.test_value_product --candidates 4 --chain --x86 --aie

Validated here: ORT exactly matches the integer reference for C=1 and C=4; from_onnx/write succeed standalone C=1,C=4 and chained C=4 (12 tiles). Vitis x86 and AIE simulation were unavailable here, so the C++ kernel needs validation in your Vitis environment. Standalone C=8 fails physical placement due to a switch stream-port limit; start with C=4.LeWM causal attention value product (P @ V)

Extract into the aie4ml checkout with the existing custom qk_scores and causal_softmax operations. The two registration modules are deliberately NOT overwritten by this bundle, since your checkout also contains other custom registrations. Add `value_product` to the imports in:
  src/aie4ml/frontends/onnx/handlers/__init__.py
  src/aie4ml/op_impls/families/__init__.py
Also add `value_product` to the latter file's __all__ list. These changes are already applied in the accompanying working checkout.

Check numerics and graph import:
  python -m experiments.value_product.test_value_product --candidates 1 4 --chain
Emit standalone and chained projects:
  python -m experiments.value_product.test_value_product --candidates 4 --chain --write
On your machine with Vitis, compile and run simulators:
  python -m experiments.value_product.test_value_product --candidates 4 --chain --x86 --aie

Validated here: ORT exactly matches the integer reference for C=1 and C=4; from_onnx/write succeed standalone C=1,C=4 and chained C=4 (12 tiles). Vitis x86 and AIE simulation were unavailable here, so the C++ kernel needs validation in your Vitis environment. Standalone C=8 fails physical placement due to a switch stream-port limit; start with C=4.