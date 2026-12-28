# HY4 Flash pack_attention_projections

## Description

- **Function**: Pack projection fields and rotate private absorbed queries on the sliding-window decode path.
- **Location and callers**: [implementation](../hy_v4_flash/pack_attention_projections.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). [Sliding-window attention](../../../models/hy_v4_flash/attention.py) and [cache preparation](../../../models/hy_v4_flash/attention_utils.py) own the in-place path. Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `Prefill: split query[..., :D_nope], query[..., D_nope:], KV[..., :D_latent], KV[..., D_latent:]. Decode: copy only the strided rotary Q/K fields into native contiguous views.`
- **Algorithm flow**: Prefill launches one combined grid for Q and KV field copies. Decode retains already-contiguous/no-copy aliases and only fuses the two rotary copies when its geometry gate accepts the views. For compatible sliding-window queries, `_rotate_query_tiles` loads interleaved M-RoPE coordinates for eight heads at a time. Each pair becomes `(a*cos - b*sin, b*cos + a*sin)`. One tile also rotates K into fresh storage.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
pack_attention_projections(query, kv, rope_dim)
pack_decode_rotary_inputs(query, key)
rotate_absorbed_query_(query, key, positions, rope)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query | Input, in/out for `rotate_absorbed_query_` | Prefill [T,H,D_nope+R], or Decode rotary [T,H,64] | Floating / BF16 for Decode fusion | ND; Decode source strides passed |
| kv, key | Input | Prefill [T,D_latent+R], or Decode rotary [T,64] | Floating / matching BF16 for Decode | ND |
| rope_dim | Attribute | Trailing rotary field width | Host int | N/A |
| positions | Input | Three coordinate rows, shape `[3,T]` | INT32 or INT64 | ND with element strides |
| rope | Attribute | Interleaved M-RoPE with a contiguous `[L,64]` cosine and sine table | BF16 table | ND |
| return | Output | Fresh rotated K or None for `rotate_absorbed_query_`.  Four fresh Prefill fields; two packed Decode rotary fields, or None when Decode fusion is ineligible | Input dtypes / tuple / None | Native contiguous field layouts |

## Constraints

Prefill expects dense projection storage and positive compatible split widths. Decode requires matching NPU BF16 Q/K, nonempty rows, 64 rotary channels, head count within the wrapper constant, matching devices and both source views noncontiguous. Ineligible Decode inputs return None, preserving caller-managed aliases/copies. It deliberately does not repack latent/non-rotary views or change RMSNorm strides. The two packing functions leave inputs unchanged.

Only `rotate_absorbed_query_` writes to an input. The caller must own a fresh QuantMLAProlog BF16 projection, with no remaining consumers of its unrotated tail. The query view has shape `[T,64,64]` and strides `[36864,576,1]`. Its leading 512 latent channels stay intact. The read-only K view has shape `[T,64]` and strides `[576,1]`. This path requires 1 through 511 rows on one NPU, three nonnegative rotary sections summing to 32, and valid positions in the phase table. Replays must refresh the projection and the positions in the captured buffers on each invocation.

Ineligible calls return None before writing any data. The caller keeps its existing rotary fallback. Reusing the full query instead of concatenating the two fields additionally requires matching storage, strides, dimensions and consecutive field offsets.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_rotate_query_tiles` | `qs0`, `qs1`, `ks0`, `HEADS`, `BLOCK`, `H`, `W` | `triton.jit(do_not_specialize=['length', 'ps0', 'ps1'])` |
| `_split_rope_projection` | `MAIN`, `ROPE`, `BLOCK` | `triton.jit` |
| `_pack_attention_projections` | `HEADS`, `NOPE`, `LATENT`, `ROPE`, `Q_TILE`, `KV_TILE` | `triton.jit(do_not_specialize=['rows', 'q_programs'])` |
| `_pack_decode_rotary_inputs` | `ROWS`, `HEADS`, `WIDTH`, `Q_ROW`, `Q_HEAD`, `Q_COL`, `K_ROW`, `K_COL`, `HEAD_BLOCK` | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**. The sliding-window fast path replaces packing, phase lookup, rotary arithmetic and concatenation with one tiled rotary launch and a checked view of the private projection. The independent fallback retains the previous layout.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The NPU tests cover byte equality of the full query and rotated key, preservation of the source KV storage, graph replay with changing coordinates and fallback on incompatible views.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_model.py -k absorbed_query_rotary
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
