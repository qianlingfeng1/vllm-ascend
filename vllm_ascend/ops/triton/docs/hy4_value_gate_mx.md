# HY4 decode value projection and gate

The [operator](../hy_v4_flash/value_gate_mx.py) prepares the MXFP8 input
to the HY4 output projection on Ascend 950. It is used only during graph
capture when the paged attention branch and quantizer support this path.

## Inputs

- `context` is BF16, shaped `[tokens, heads, 512]`. The token-major and
  head-major contiguous layouts are accepted.
- `w` contains BF16 absorbed value matrices, shaped `[heads, 512, 256]`.
- `gate` is a contiguous BF16 tensor of sigmoid values, shaped
  `[tokens, heads * 256]`. The consumer waits for the gate stream.
- Optional `slots` is a contiguous INT32 or INT64 vector, one per token.
  A negative slot zeros that row before multiplying by the gate.
- The graph supports 1 to 12 query rows. No input is modified.

## Arithmetic and fallback

Each program computes one head with two 256-wide reduction blocks. The
matrix result rounds to BF16 before masking. The gate product rounds to
BF16 again before per-32 maximum-exponent MXFP8 encoding. The result
contains E4M3 values in `[tokens, heads * 256]` and exponent bytes in
`[tokens, 4 * heads, 2]`. The existing quantized output projection consumes
both tensors directly. The operator returns `None` when the tensor format,
strides or other prerequisites are unsupported. That case uses the existing
head projection, gate and dynamic quantizer in their original order.

The [device test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_value_gate_mx.py)
compares both MXFP8 components as bytes after actual graph replay.
