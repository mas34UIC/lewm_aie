import json
from pathlib import Path

from aie4ml.aie_types import AIEDataType
from aie4ml.device_catalog import lookup_device
from aie4ml.simulation import (
    IOLayout, IOPortLayout, prepare_inputs, write_input_files,
)
from test_conditional_block import input_codes

project = Path("experiments/conditional_block/conditional_mlp_hidden")
saved = json.loads((project / "aie_pipeline.json").read_text())

ports = {"input": {}, "output": {}}
for item in saved["physical"]["plan"]["io_ports"]:
    port = IOPortLayout(
        port=int(item["port"]),
        tensor=item["tensor"],
        staging=item["staging"],
        dtype=AIEDataType.from_dict(item["dtype"]),
    )
    ports[item["direction"]].setdefault(item["tensor"], []).append(port)

layout = IOLayout(
    inputs=ports["input"],
    outputs=ports["output"],
)
prepared = prepare_inputs(
    layout, input_codes(43), iterations=1, quantize=False
)
write_input_files(
    project, layout, prepared,
    plio_width_bits=lookup_device(saved["device"])["PLIOWidthBits"],
)