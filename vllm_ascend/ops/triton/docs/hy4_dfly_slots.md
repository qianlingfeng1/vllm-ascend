# fused_dfly_slots

## Description

HY4 DFly uses a shared history and a causal local tail when calling quantized
sparse flash attention (QSFA). Four programs per request each translate 512
logical positions to physical cache slots and broadcast the result across
queries. The first program also subtracts the anchor from valid local positions
and fills the remainder of the local tile with -1.

## Parameters

| Name | Direction | Shape and type | Meaning |
| --- | --- | --- | --- |
| history | Input | [B,2048] int32 or int64 | Logical token positions shared across queries |
| tail | Input | [B,W,W] int32 or int64 | Local positions for each query |
| first | Input | [B,1,1] int32 or int64 | Position of the anchor |
| pages | Input | [B,N] int32 | Logical to physical page IDs |
| page | Attribute | Integer | Tokens per page |
| result | Output | [B,W,1,2176] int32 | 128 local offsets followed by 2048 physical slots |

## Constraints

Used during Ascend 950 graph capture on the existing C8 QSFA path. Supports
1 to 8 queries, at most 768 query rows, page sizes 64 and 128, and 1 to
16384 table columns. History, tail and table require unit last strides.
All tensors must be on the same NPU. Inputs are read-only. The wrapper
returns `None` on unsupported layouts and the caller uses `dfly_physical_slots`.
Triton specializes on the query width, page size and the next power of two of
the table width. The batch controls the grid size.

Valid nonnegative history positions must refer to an allocated page table
column. A position p maps to `pages[b,p//page] * page + p%page`.
Negative positions denote padding and retain -1. The kernel also masks
out-of-range page indices to prevent invalid reads.

## Origin and Differences

The reference implementation uses separate gather, mask, integer conversion,
padding and concatenation operations. The fused implementation writes the
same layout directly and leaves the underlying attention operator unchanged.

## Test Cases

[Device tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_slots.py)
compare every integer slot to the reference and exercise graph replay with
changed table contents, anchors and causal masks. Declined inputs are checked
for mutation.

## Example

```python
import torch
from vllm_ascend.ops.triton.hy_v4_flash.dfly_slots import fused_dfly_slots

h = torch.arange(2048, device="npu")[None]
t = torch.full((1, 1, 1), 2048, device="npu", dtype=torch.int64)
pages = torch.arange(16, device="npu", dtype=torch.int32)[None]
out = fused_dfly_slots(h, t, t, pages, 128)
assert out.shape == (1, 1, 1, 2176)
```
