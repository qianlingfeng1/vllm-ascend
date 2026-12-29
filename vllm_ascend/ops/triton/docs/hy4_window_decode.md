# HY4 Flash sliding-window decode on Ascend 950

The packed C8 page remains authoritative for KV transfer. The FlashMLA adapter
also needs a request-owned BF16 ring. The dual writer reads the quantized latent
and its four FP32 scales once. Four programs reconstruct 128 latent channels
each, one writes the 64 rotary channels, and one writes the scales and clears
padding. Ring and physical slots are independent. A negative slot suppresses
only its own store. Other layouts keep the separate writers.

Run the operator checks on a 950 device with
`pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_window_decode.py`.

## Fused query and cache preparation

The Q6 path waits for the KV connector before reading history. Each program
imports up to eight old rows and rotates eight query heads. Only the first head
group publishes new keys. The ring must hold the complete 512-token history
plus the query group, and physical pages can contain 64 or 128 tokens.

The active CANN quantizer builds a per-device FP32 scale table indexed by the
BF16 block maximum before graph capture. It covers all 32,768 magnitudes.
The packed output uses E4M3FN and four groups of 128. The dense ring uses the
decoded codes multiplied by the same scales. Unsupported layouts decline
before writing, so the ordinary rotation and dual writer remain available.

The absorbed query is private to this forward. Rotating its final 64 channels
in place leaves all 512 latent channels intact and keeps the original
576-channel allocation available to FlashMLA.

## Projection and gating

When FlashMLA returns a transposed view of head-major BF16 rows, the native
transpose batch matmul consumes that allocation directly. Other layouts use
the existing head-wise projection.

The complete projection supplies all output rows. If preparation declines,
the fallback initializes the destination before calling the generic backend.

The gate masks invalid rows before multiplying by the rounded BF16 sigmoid.
Each program handles 8192 contiguous elements of one row. The existing CANN
MXFP8 quantizer still processes the product when the output projection needs it.

## Shared ring plan

For 4, 8 or 16 requests with six queries each, one program per request builds
the page rotation, live counts, cache lengths, writes and optional history
import. All request data is read on replay, including cold admission flags.
A plan is shared only within the existing forward-context and stream key.
All other shapes retain the tensor implementation.

## Shared gate input

The overlapped gate can reuse the prolog's MXFP8 input and scale when the
unsharded projection has the same group size and scaling algorithm. Both
tensors are recorded on the gate stream. Hooks, custom operators, bias and
padding retain independent input preparation.
