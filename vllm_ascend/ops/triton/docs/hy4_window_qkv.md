# HY4 Flash window QKV preparation

## Description

[The operator](../hy_v4_flash/window_qkv.py) applies interleaved multi-axis RoPE to the last 64 channels
of a private absorbed query and its shared key. Each latent row is quantized in four blocks of 128.
The same FP8 bits and FP32 scales supply the authoritative paged C8 store and its BF16 ring view.
An admitted request can import its visible C8 history into the ring on the same launch.

The [HY4 FlashMLA caller](../../../models/hy_v4_flash/flashmla.py) supplies the window plan after the
connector wait. The graph reuses storage addresses while the position, page table and validity values
are refreshed. The normal writer remains active if preparation declines.

## Parameters

```python
make_scale_table(device)
prepare_window_qkv_(rope, mpos, q, pe, x, lut, ring, slots, physical, cache,
                    *, table=None, history=None, destinations=None, page=128)
```

| Input | Shape and dtype | Use |
|---|---|---|
| rope, mpos | Interleaved mRoPE module and integer [3, N] | Select temporal, height and width coordinates |
| q | BF16 [N, 64, 64] view with head stride 576 | Update rotary tail in place |
| pe, x | BF16 [N, 64] and [N, 512] | Read-only rotary and latent KV projections |
| lut | FP32 [32768] | Native quantizer scale for each BF16 magnitude bit pattern |
| ring | BF16 [capacity, 576] | Reconstructed latent and rotated key |
| slots, physical | Integer vectors of length N | Independent destinations for the ring and packed cache |
| cache | Contiguous byte matrix | Packed C8 rows with optional zero-filled sidecars |
| table | Optional integer [B, blocks] | Map imported positions to physical pages |
| history, destinations | Optional integer [B, window] | Source positions and ring destinations for admitted requests |
| page | 64 or 128 | Physical page size in rows |

## Constraints

The A5 PD decode path uses 1 to 96 tokens, 64 heads, a 512-wide latent and a 64-wide rotary tail.
The packed row is 656 to 1168 bytes, aligned to four bytes. Live destinations are distinct and in
bounds. The ring reserves page zero and has space for all imported rows plus the new query group.
History always precedes the new rows. Negative slots suppress their respective stores.
The wrapper returns false before any writes if the layout is unsupported.

## Origin and Differences

The reference uses query rotation, native dynamic block quantization, a history import and two cache
writes. The fused path uses eight heads per program. Only the first program of each row writes K and V.
Each program also handles up to eight imported rows. The scale table uses the local quantizer during
model initialization and is shared on one device. It occupies 128 KiB per device.
Row count and positions are runtime data. Strides, rotary sections, packed width, physical page size,
history width and whether imports are enabled specialize the kernel.

## Test Cases

[Window graph tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_window_writes.py)
compare every query and cache byte with the independent operations. Cases cover dynamic position and
page mappings, wraparound, masked writes, mixed admission, zero-valued blocks and unsupported layouts.

## Example

```python
lut = make_scale_table(q.device)
written = prepare_window_qkv_(
    rope, positions, q[:, :, 512:], kv[:, 512:], kv[:, :512],
    lut, ring, slots, physical, cache,
)
```

Skip the fallback rotation and write only when `written` is true.
