from __future__ import annotations

from ....aie_types import FloatIntent
from ....ir import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver
from ...utils.io import view_shape
from ...utils.precision import resolve_exact_storage_dtype

from ....aie_types import FloatIntent, QuantIntent


@family_resolver('add')
class AddFamilyResolver(FamilyResolver):
    op_type = 'add'

    def validate_structure(self, node, _device) -> None:
        lhs_tensor = input_tensor_for_role(node, 'lhs')
        rhs_tensor = input_tensor_for_role(node, 'rhs')
        lhs_shape = tuple(int(x) for x in view_shape(node, lhs_tensor, 'inputs'))
        rhs_shape = tuple(int(x) for x in view_shape(node, rhs_tensor, 'inputs'))
        if len(lhs_shape) < 2:
            raise ValueError(f'{node.name}: elementwise Add requires rank>=2, got {len(lhs_shape)}.')
        if lhs_shape != rhs_shape:
            raise ValueError(
                f'{node.name}: elementwise Add requires exact-shape inputs, got {lhs_shape} and {rhs_shape}.'
            )
        tensors = (lhs_tensor, rhs_tensor, node.outputs[0])
        if any(isinstance(t.precision, FloatIntent) for t in tensors):
            if not all(isinstance(t.precision, FloatIntent) for t in tensors):
                raise ValueError(f'{node.name}: elementwise Add requires lhs/rhs/output to share float precision.')
        precision_lhs = resolve_exact_storage_dtype(lhs_tensor.precision, namespace='lhs', layer_name=node.name)
        precision_rhs = resolve_exact_storage_dtype(rhs_tensor.precision, namespace='rhs', layer_name=node.name)
        precision_out = resolve_exact_storage_dtype(node.outputs[0].precision, namespace='output', layer_name=node.name)
        if precision_lhs != precision_rhs or precision_lhs != precision_out:
            raise ValueError(f'{node.name}: elementwise Add requires lhs/rhs/output to use the same storage type.')


@family_resolver('dynamic_affine')
class DynamicAffineFamilyResolver(FamilyResolver):
    """First implementation: exact-shape, signed INT8 X * G + B."""

    op_type = 'dynamic_affine'

    def validate_structure(self, node, _device) -> None:
        if len(node.inputs) != 3 or len(node.outputs) != 1:
            raise ValueError(
                f'{node.name}: dynamic_affine requires three inputs '
                'and one output.'
            )

        x = input_tensor_for_role(node, 'x')
        gain = input_tensor_for_role(node, 'gain')
        shift = input_tensor_for_role(node, 'shift')
        output = node.outputs[0]

        shapes = {
            'x': tuple(view_shape(node, x, 'inputs')),
            'gain': tuple(view_shape(node, gain, 'inputs')),
            'shift': tuple(view_shape(node, shift, 'inputs')),
            'output': tuple(view_shape(node, output, 'outputs')),
        }
        if len(shapes['x']) != 2:
            raise ValueError(
                f'{node.name}: first dynamic_affine variant expects rank 2; '
                f'got {shapes["x"]}.'
            )
        if len(set(shapes.values())) != 1:
            raise ValueError(
                f'{node.name}: dynamic_affine requires identical viewed shapes; '
                f'got {shapes}.'
            )

        for role, tensor in (
            ('x', x), ('gain', gain), ('shift', shift), ('output', output)
        ):
            intent = tensor.precision
            if (
                not isinstance(intent, QuantIntent)
                or intent.width != 8
                or not intent.signed
            ):
                raise ValueError(
                    f'{node.name}: {role} must have signed INT8 quantization '
                    f'intent; got {intent}.'
                )

        # Product codes have frac_x + frac_gain fractional bits.
        product_frac = x.precision.frac + gain.precision.frac
        bias_shift = product_frac - shift.precision.frac
        output_shift = product_frac - output.precision.frac

        # Version one aligns B by left-shifting it into the product domain,
        # then right-shifts the completed sum to the output domain.
        if bias_shift < 0 or output_shift < 0:
            raise ValueError(
                f'{node.name}: unsupported scales: product frac={product_frac}, '
                f'shift frac={shift.precision.frac}, '
                f'output frac={output.precision.frac}. '
                'The first kernel requires nonnegative bias and output shifts.'
            )

        # Conservative bound for signed INT8 inputs, assuming an INT32
        # accumulator. Each input code can have magnitude as large as 128.
        worst_magnitude = 128 * 128 + (128 << bias_shift)
        if worst_magnitude > (1 << 31) - 1:
            raise ValueError(
                f'{node.name}: aligned multiply-add may exceed INT32; '
                f'bias_shift={bias_shift}.'
            )
