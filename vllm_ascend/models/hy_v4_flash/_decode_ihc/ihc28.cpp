// SPDX-License-Identifier: Apache-2.0
// A5 iHC decode, BF16, no shift or mid RMS. Uses the local CANN 9.3
// compute primitives to keep all projection and normalization rounding.
#include "kernel_operator.h"
#include "compute/mega_mhc_pre.h"
#include "mega_mhc_quant_output.h"
#ifndef HYPER_RMS_REUSE
#define HYPER_RMS_REUSE 0
#endif
#ifndef HYPER_RMS0
#define HYPER_RMS0 0
#endif
#if HYPER_RMS0
#include "norm_common/reduce_common_regbase.h"
#endif

#ifndef HYPER_BASE_K
#define HYPER_BASE_K 256
#endif
#ifndef HYPER_PACK
#define HYPER_PACK 0
#endif
#ifndef HYPER_DUAL
#define HYPER_DUAL 0
#endif
#if HYPER_DUAL && HYPER_RMS0 && (!defined(HYPER_COMBINED) || HYPER_RMS0 != 2)
#error "Dual + RMS requires the separate 176-byte combined ABI and per-branch RSTD"
#endif
#ifndef HYPER_CUBE
#define HYPER_CUBE 0
#endif
#ifndef HYPER_RESIDUAL_EARLY
#define HYPER_RESIDUAL_EARLY 0
#endif
#ifndef HYPER_FIXED_ROWS
#define HYPER_FIXED_ROWS 0
#endif
#ifndef HYPER_EARLY
#define HYPER_EARLY 0
#endif
#ifndef HYPER_GATE
#define HYPER_GATE 0
#endif
#ifndef HYPER_HF
#define HYPER_HF 0
#endif

namespace MegaMhc {
constexpr uint32_t kProjectionColumns = 8;
constexpr uint32_t kMaxProjectionMStages = 2;
}

struct MegaMhcTilingData {
    static constexpr uint32_t k = 12288;
    static constexpr uint32_t nzN = 16;
    static constexpr uint32_t l1K = 512;
    static constexpr uint32_t baseK = HYPER_BASE_K;
    static constexpr uint32_t l1ASlotElements = 16 * l1K;
    static constexpr uint32_t l1BSlotElements = 16 * l1K;
    static constexpr uint32_t l1BOffsetElements = 2 * l1ASlotElements;
    static constexpr uint32_t l1PeakBytes = (l1BOffsetElements + 2 * l1BSlotElements) * sizeof(float);
    static constexpr uint32_t projectionBResident = 0;
    static constexpr uint32_t projectionMStages = 1;
    static constexpr uint32_t l0ASlotElements = 16 * baseK;
    static constexpr uint32_t l0BSlotElements = 16 * baseK;
    static constexpr uint32_t l0CSlotElements = 16 * 16;
    static constexpr uint32_t loadMStride = 1;
    static constexpr uint32_t loadNStride = 1;
    static constexpr uint32_t fullL0LoadKStep = baseK / 8;
    static constexpr uint32_t mmadNeedsBarrier = 1;
};
#include "hyper_cube.h"

struct HyperArgs {
    uint64_t x, oldResidual, previousPost, projection, scales, bases, norm, identity;
    uint64_t newResidual, newPost, out, outScale, partial, squares;
    uint32_t rows, outputMode;
    float normEps, hcNormEps, gateEps, magnitude;
#if HYPER_RMS0
    uint64_t gamma0, inverse0, normalized0;
    float eps0;
    uint32_t diagnostics;
    uint64_t router;
#endif
#if HYPER_DUAL
    uint64_t unquantized;
#endif
};

namespace Hy {
using namespace AscendC;
using T = bfloat16_t;
namespace C = MegaMhc::Compute;

constexpr uint32_t D = 3072;
constexpr uint32_t K = 4 * D;
constexpr uint32_t Tile = 512;
constexpr uint32_t Aics = K / Tile;
constexpr uint32_t PerHead = D / Tile;
constexpr uint32_t TileM = 16;
constexpr uint32_t VecM = 8;
constexpr uint32_t PartN = 16;
constexpr uint32_t MaxRows = 12;
static_assert(Tile % HYPER_BASE_K == 0);
static_assert(HYPER_BASE_K <= 512);

template<typename U>
__aicore__ inline GlobalTensor<U> Gm(uint64_t addr)
{
    GlobalTensor<U> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(addr));
    return g;
}

template<typename U>
__aicore__ inline __ubuf__ U* Ub(const LocalTensor<U>& t)
{
    return reinterpret_cast<__ubuf__ U*>(t.GetPhyAddr());
}

template<typename U>
__aicore__ inline void Load(const LocalTensor<U>& ub, const GlobalTensor<U>& gm, uint32_t count,
                             uint32_t rows = 1, uint32_t gap = 0)
{
    DataCopyExtParams p{static_cast<uint16_t>(rows), static_cast<uint32_t>(count * sizeof(U)),
                        static_cast<uint32_t>(gap * sizeof(U)), 0, 0};
    DataCopyPadExtParams<U> pad{false, 0, 0, 0};
    DataCopyPad(ub, gm, p, pad);
}

template<typename U>
__aicore__ inline void Store(const GlobalTensor<U>& gm, const LocalTensor<U>& ub, uint32_t count,
                              uint32_t rows = 1, uint32_t gap = 0)
{
    DataCopyExtParams p{static_cast<uint16_t>(rows), static_cast<uint32_t>(count * sizeof(U)),
                        0, static_cast<uint32_t>(gap * sizeof(U)), 0};
    DataCopyPad(gm, ub, p);
}

__aicore__ inline void CubePart(const HyperArgs& args, TPipe* pipe)
{
    const uint32_t shard = GetBlockIdx();
#if HYPER_CUBE
    // Only a single 512-wide reduction window is needed on this Cube.
    // Stage the full B tile into L0B before waiting for paired AIVs.
    constexpr uint32_t l1Elements = Tile * TileM;
    constexpr uint32_t half = Tile / 2;
    constexpr uint32_t l0Step = half * TileM;
    TBuf<TPosition::A1> backing;
    pipe->InitBuffer(backing, 2 * l1Elements * sizeof(float));
    auto l1 = backing.Get<float>();
    LocalTensor<float> lhs(TPosition::A2, 0, l1Elements);
    LocalTensor<float> rhs(TPosition::B2, 0, l1Elements);
    LocalTensor<float> result(TPosition::CO1, 0, TileM * PartN);
    SetHF32Mode(0);
    SetHF32TransMode(0);
    Nd2NzParams mat{};
    mat.ndNum = mat.srcNdMatrixStride = mat.dstNzMatrixStride = mat.dstNzNStride = 1;
    mat.nValue = 8;
    mat.dValue = Tile;
    mat.srcDValue = K;
    mat.dstNzC0Stride = PartN;
    DataCopy(l1[l1Elements], Gm<float>(args.projection)[shard * Tile], mat);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData2DParamsV2 panel{};
    panel.mStep = panel.srcStride = panel.dstStride = 1;
    panel.kStep = Tile / 8;
    panel.ifTranspose = false;
    LoadData(rhs, l1[l1Elements], panel);

    CrossCoreWaitFlag<4, PIPE_MTE1>(8);
    CrossCoreWaitFlag<4, PIPE_MTE1>(24);
    panel.kStep = half / 8;
    MmadParams p{};
    p.m = TileM;
    p.n = PartN;
    p.k = half;
    p.disableGemv = true;
    p.cmatrixSource = false;
    p.cmatrixInitVal = true;
    p.unitFlag = 0;
    LoadData(lhs, l1, panel);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    LoadData(lhs[l0Step], l1[l0Step], panel);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    Mmad(result, lhs, rhs, p);
    PipeBarrier<PIPE_M>();
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
    p.cmatrixInitVal = false;
    Mmad(result, lhs[l0Step], rhs[l0Step], p);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    DataCopyCO12DstParams layout{};
    layout.nSize = layout.dstStride = PartN;
    layout.mSize = args.rows;
    layout.srcStride = TileM;
    layout.nz2ndEn = true;
    layout.quantPre = QuantMode_t::NoQuant;
    SetFixpipeNz2ndFlag(1, 1, 1);
    DataCopy(Gm<float>(args.partial)[shard * args.rows * PartN], result, layout);
#else
    MegaMhcTilingData plan;
    MegaMhc::Cube::ProjectionCube<HYPER_HF != 0> cube;
    cube.Init(pipe, &plan);
    cube.LoadB(Gm<float>(args.projection), shard * Tile, Tile, 0);
    CrossCoreWaitFlag<4, PIPE_MTE1>(8);
    CrossCoreWaitFlag<4, PIPE_MTE1>(24);
    cube.AcceptDirectA(0);
    cube.ComputeL1Tile(args.rows, TileM, Tile / HYPER_BASE_K, 0, 0, true, true, 0,
                       Gm<float>(args.partial), shard * args.rows * PartN);
    cube.End();
#endif
    CrossCoreSetFlag<2, PIPE_FIX>(9);
}

// Project only the selected output stream of the 4 x 4 residual mixing
// matrix, retaining all four source terms in upstream order. Even zero
// coefficients matter for signed zero and exceptional values.
__aicore__ inline void PostOne(__ubuf__ T* x, __ubuf__ T* res, __ubuf__ float* gates,
                               __ubuf__ float* matrix, __ubuf__ T* y,
                               uint32_t rows, uint32_t head, __ubuf__ float* packed,
                               __ubuf__ float* squares
#if HYPER_RMS0
                               , __ubuf__ T* gamma0, __ubuf__ float* rstd
#if HYPER_RMS_REUSE
                               , __ubuf__ T* source
#endif
#endif
                               )
{
    const uint16_t m = static_cast<uint16_t>(rows);
    const uint16_t chunks = static_cast<uint16_t>(Tile / 64);
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = C::MaskForCount(64U);
        Reg::RegTensor<T> b;
        Reg::RegTensor<float> v, w0, w1, w2, w3, a, sum, term;
#if HYPER_RMS0
        Reg::RegTensor<float> inverse, gamma;
#endif
#if HYPER_PACK
        Reg::RegTensor<float> accum, total, rounded;
#endif
        for (uint16_t i = 0; i < m; ++i) {
            auto w = matrix + i * 16 + head;
#if HYPER_RMS0 == 1
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inverse, rstd + i * 8);
#elif HYPER_RMS0 == 2
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inverse, rstd + i);
#endif
#if HYPER_PACK
            auto nz = packed + i * 8;
            Reg::Duplicate(accum, 0.f);
#endif
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w0, w);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w1, w + 4);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w2, w + 8);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w3, w + 12);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(a, gates + i * 4 + head);
            for (uint16_t j = 0; j < chunks; ++j) {
                auto z = res + i * 4 * Tile + j * 64;
                auto offset = i * Tile + j * 64;
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(b, z);
                Reg::Cast<float, T, C::kCastInputToFloat>(v, b, mask);
                Reg::Mul(sum, v, w0, mask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(b, z + Tile);
                Reg::Cast<float, T, C::kCastInputToFloat>(v, b, mask);
                Reg::MulAddDst(sum, v, w1, mask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(b, z + 2 * Tile);
                Reg::Cast<float, T, C::kCastInputToFloat>(v, b, mask);
                Reg::MulAddDst(sum, v, w2, mask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(b, z + 3 * Tile);
                Reg::Cast<float, T, C::kCastInputToFloat>(v, b, mask);
                Reg::MulAddDst(sum, v, w3, mask);
#if HYPER_RMS_REUSE
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(b, source + i * D + j * 64);
#else
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(b, x + offset);
#endif
                Reg::Cast<float, T, C::kCastInputToFloat>(v, b, mask);
#if HYPER_RMS0
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(b, gamma0 + j * 64);
                Reg::Cast<float, T, C::kCastInputToFloat>(gamma, b, mask);
                Reg::Mul(v, v, inverse, mask);
                Reg::Mul(v, v, gamma, mask);
                // The separate RMSNorm writes BF16 before downstream Post.
                Reg::Cast<T, float, C::kCastFloatToInput>(b, v, mask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(x + offset, b, mask);
                Reg::Cast<float, T, C::kCastInputToFloat>(v, b, mask);
#endif
                Reg::Mul(term, v, a, mask);
                Reg::Add(sum, sum, term, mask);
                Reg::Cast<T, float, C::kCastFloatToInput>(b, sum, mask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(y + offset, b, mask);
#if HYPER_PACK
                // The rounded BF16 residual (not the FP32 sum) is the
                // projection input. Carry it in a register into the NZ
                // store and the ordered 64-lane sum of squares.
                Reg::Cast<float, T, C::kCastInputToFloat>(rounded, b, mask);
                Reg::MulAddDst(accum, rounded, rounded, mask);
                Reg::StoreAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
                    nz, rounded, VecM, 8U * VecM, mask);
#endif
            }
#if HYPER_PACK
            Reg::Reduce<Reg::ReduceType::SUM>(total, accum, mask);
            Reg::Store<float>(squares + i, total, 1U);
#endif
        }
    }
}

#if HYPER_RMS0
// The production 3072-wide standalone RMSNorm uses its own pairwise
// reduction tree. Reuse its primitive, including the protected RSTD step.
__aicore__ inline void Rstd0(const HyperArgs& args, const LocalTensor<uint8_t>& bank,
                             uint32_t first, uint32_t count)
{
    auto all = bank[117760].ReinterpretCast<T>();
    auto tmp = bank[154624].ReinterpretCast<float>();
    auto sums = bank[155648].ReinterpretCast<float>();
    auto inv = bank[155904].ReinterpretCast<float>();
#if HYPER_RMS_REUSE != 2
    Load(all, Gm<T>(args.x)[first * D], count * D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
#endif
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
    NormCommon::NormCommonRegbase::CalculateSquareReduceSum<T>(
        all, sums, tmp, static_cast<uint16_t>(count), D, D, 2048, 8, D);
    NormCommon::ComputeRstdNewtonRaphson<false, true>(sums, inv, count, args.eps0, 1.f / float(D), 64);
#if HYPER_RMS0 == 1
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    Store(Gm<float>(args.inverse0)[first * 8], inv, 1);
#else
    if (args.diagnostics != 0 && GetBlockIdx() / 2 == 0) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        Store(Gm<float>(args.inverse0)[first], inv, count);
    }
#endif
}
#endif

__aicore__ inline void Produce(const HyperArgs& args, const LocalTensor<uint8_t>& bank)
{
    const uint32_t shard = GetBlockIdx() / 2;
    const uint32_t halfRows = (args.rows + 1) / 2;
    const uint32_t sub = GetSubBlockIdx();
    const uint32_t begin = sub * halfRows;
    const uint32_t rows = sub == 0 ? halfRows : args.rows - halfRows;
    const uint32_t head = shard / PerHead;
    const uint32_t z = (shard % PerHead) * Tile;
#if HYPER_RMS0 == 1
    // The six auxiliary AIVs publish RSTD while these producers prefetch inputs.
#elif HYPER_RMS0 == 2
    if (rows != 0) {
#if HYPER_RMS_REUSE == 2
        Load(bank[117760].ReinterpretCast<T>(), Gm<T>(args.x)[begin * D], rows * D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
#else
        Rstd0(args, bank, begin, rows);
#endif
    }
#endif
    if (rows != 0) {
        auto x = bank.ReinterpretCast<T>();
        auto residual = bank[8192].ReinterpretCast<T>();
        auto y = bank[40960].ReinterpretCast<T>();
        auto stage = bank[49152].ReinterpretCast<float>();
        auto gates = bank[65536].ReinterpretCast<float>();
        auto matrix = bank[65792].ReinterpretCast<float>();
        auto squares = bank[66304].ReinterpretCast<float>();
#if HYPER_RMS_REUSE
        auto source = bank[117760].ReinterpretCast<T>()[z];
#else
        Load(x, Gm<T>(args.x)[begin * D + z], Tile, rows, D - Tile);
#endif
        Load(residual, Gm<T>(args.oldResidual)[begin * K + z], Tile, rows * 4, D - Tile);
        Load(gates, Gm<float>(args.previousPost)[begin * 4], rows * 4);
        Load(matrix, Gm<float>(args.identity)[begin * 16], rows * 16);
#if HYPER_RMS0
        auto gamma0 = bank[156160].ReinterpretCast<T>();
        auto rstd = bank[155904].ReinterpretCast<float>();
        Load(gamma0, Gm<T>(args.gamma0)[z], Tile);
#if HYPER_RMS_REUSE == 2
        Rstd0(args, bank, begin, rows);
#endif
#if HYPER_RMS0 == 1
        CrossCoreSetFlag<0, PIPE_MTE3>(7);
        CrossCoreWaitFlag<0, PIPE_MTE2>(7);
        Load(rstd, Gm<float>(args.inverse0)[begin * 8], rows * 8);
#endif
#endif
#if !HYPER_PACK
        Duplicate<float>(squares, 0.f, 64);
#endif
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PostOne(Ub(x), Ub(residual), Ub(gates), Ub(matrix), Ub(y), rows, head, Ub(stage), Ub(squares)
#if HYPER_RMS0
                , Ub(gamma0), Ub(rstd)
#if HYPER_RMS_REUSE
                , Ub(source)
#endif
#endif
        );
#if !HYPER_PACK
        C::PrepareProjectionTile<T, true>(Ub(y), rows, Tile, VecM, Ub(stage), Ub(squares));
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        LocalTensor<float> dst(TPosition::A1, begin * 8 * sizeof(float), TileM * Tile);
        DataCopyParams cp{Tile / 8, static_cast<uint16_t>(rows), static_cast<uint16_t>(VecM - rows),
                          static_cast<uint16_t>(TileM - rows)};
        DataCopy(dst, stage, cp);
        CrossCoreSetFlag<4, PIPE_MTE3>(8);
        Store(Gm<T>(args.newResidual)[begin * K + shard * Tile], y, Tile, rows, K - Tile);
        Store(Gm<float>(args.squares)[shard * TileM + sub * VecM], squares, VecM);
#if HYPER_RMS0
        if (args.diagnostics != 0 && head == 0) {
            Store(Gm<T>(args.normalized0)[begin * D + z], x, Tile, rows, D - Tile);
        }
#endif
    } else {
#if HYPER_RMS0 == 1
        CrossCoreWaitFlag<0, PIPE_MTE2>(7);
#endif
        CrossCoreSetFlag<4, PIPE_MTE3>(8);
    }
    CrossCoreWaitFlag<2, PIPE_MTE3>(9);
}

// Six auxiliary AIVs own complete output rows. AIVs 54 and 55 still
// participate in every global fence. AICs 24..27 never receive L1 data.
__aicore__ inline void Auxiliary(const HyperArgs& args, const LocalTensor<uint8_t>& bank)
{
    const uint32_t row = GetBlockIdx() - 2 * Aics;
#if HYPER_RMS0 == 1
    if (row < args.rows) {
        Rstd0(args, bank, row, 1);
    }
    CrossCoreSetFlag<0, PIPE_MTE3>(7);
    CrossCoreWaitFlag<0, PIPE_MTE2>(7);
#endif
#if HYPER_EARLY
    if (GetBlockIdx() - 2 * Aics < args.rows) {
        Load(bank[108544].ReinterpretCast<float>(), Gm<float>(args.scales), 3);
        Load(bank[108800].ReinterpretCast<float>(), Gm<float>(args.bases), 24);
        Load(bank[96256].ReinterpretCast<float>(), Gm<float>(args.norm), D);
    }
#endif
}

// All 56 AIVs rendezvous after the 24 ordered FP32 projection shards.
__aicore__ inline void Join()
{
    CrossCoreSetFlag<0, PIPE_MTE3>(10);
    CrossCoreWaitFlag<0, PIPE_MTE2>(10);
}

#if HYPER_GATE
// Each row consumes exactly the 8 gate projections, in original shard
// order. Fold the independent projection and square sums into one loop.
// Keep post epsilon correction separate from the post magnitude multiplication.
__aicore__ inline void Gates(__ubuf__ float* mm, __ubuf__ float* rms,
                             __ubuf__ float* alpha, __ubuf__ float* bias,
                             __ubuf__ float* coef, const HyperArgs& args)
{
    const float sumScale = 1.0f / static_cast<float>(K);
    const float gateEps = args.gateEps;
    const float hcNormEps = args.hcNormEps;
    const float magnitude = args.magnitude;
    const uint16_t parts = static_cast<uint16_t>(Aics);
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = C::MaskForCount(8U);
        Reg::MaskReg first4 = C::MaskForCount(4U);
        Reg::RegTensor<float> mmSum, ssSum, part, ss, inv, one, logits, exp, gates, post;
        Reg::RegTensor<float> preA, postA, scale, offset;
        Reg::RegTensor<uint32_t> offsets, idx;
        Reg::Duplicate(mmSum, 0.f, mask);
        Reg::Duplicate(ssSum, 0.f, mask);
        Reg::Duplicate(one, 1.f, mask);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(preA, alpha);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(postA, alpha + 1);
        Reg::Select(scale, preA, postA, first4);
        Reg::LoadAlign(offset, bias);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(offsets), 0);
        Reg::Adds(idx, offsets, 4U, first4);
        for (uint16_t g = 0; g < parts; ++g) {
            Reg::LoadAlign(part, mm + g * PartN);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(ss, rms + g * TileM);
            Reg::Add(mmSum, mmSum, part, mask);
            Reg::Add(ssSum, ssSum, ss, mask);
        }
        Reg::Muls(ssSum, ssSum, sumScale, mask);
        Reg::Adds(ssSum, ssSum, hcNormEps, mask);
        Reg::Sqrt(inv, ssSum, mask);
        Reg::Div(inv, one, inv, mask);
        Reg::Mul(logits, mmSum, inv, mask);
        Reg::Mul(logits, logits, scale, mask);
        Reg::Add(logits, logits, offset, mask);
        Reg::Muls(logits, logits, -1.f, mask);
        Reg::Exp(exp, logits, mask);
        Reg::Add(exp, exp, one, mask);
        Reg::Div(gates, one, exp, mask);
        Reg::Gather(post, gates, idx);
        Reg::Muls(post, post, magnitude, first4);
        Reg::Adds(post, post, gateEps, first4);
        Reg::Adds(gates, gates, gateEps, first4);
        Reg::Store<float>(coef + 32, post, 4);
        Reg::Store<float>(coef, gates, 4);
    }
}
#endif

__aicore__ inline void Finish(const HyperArgs& args, const LocalTensor<uint8_t>& bank,
                              C::MxFp8Output<T>& mx)
{
    const uint32_t row = GetBlockIdx() - 2 * Aics;
    if (row >= args.rows) {
        return;
    }
    const uint32_t halfRows = (args.rows + 1) / 2;
    const uint32_t stat = row < halfRows ? row : VecM + row - halfRows;
    auto mm = bank[67584].ReinterpretCast<float>();
    auto rms = bank[69632].ReinterpretCast<float>();
    auto residual = bank[71680].ReinterpretCast<T>();
    auto norm = bank[96256].ReinterpretCast<float>();
    auto alpha = bank[108544].ReinterpretCast<float>();
    auto bias = bank[108800].ReinterpretCast<float>();
    auto coefficients = bank[109056].ReinterpretCast<float>();
    auto stats = bank[110080].ReinterpretCast<float>();
    auto y = bank[110336].ReinterpretCast<T>();
    Load(mm, Gm<float>(args.partial)[row * PartN], PartN, Aics, (args.rows - 1) * PartN);
#if !HYPER_RESIDUAL_EARLY
    Load(rms, Gm<float>(args.squares), Aics * TileM);
#endif
#if !HYPER_EARLY
    Load(alpha, Gm<float>(args.scales), 3);
    Load(bias, Gm<float>(args.bases), 24);
#endif
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if !HYPER_RESIDUAL_EARLY
    Load(residual, Gm<T>(args.newResidual)[row * K], K);
#endif
#if !HYPER_EARLY
    Load(norm, Gm<float>(args.norm), D);
#endif
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if HYPER_GATE
    Gates(Ub(mm), Ub(rms) + stat, Ub(alpha), Ub(bias), Ub(coefficients), args);
#else
    C::NormalizeProjectionRows(Ub(mm), Ub(rms) + stat, 1, PartN, PartN, Aics, TileM, Aics, K, args.hcNormEps);
    C::ComputeGateRows(Ub(mm), Ub(alpha), Ub(bias), args.gateEps, args.magnitude,
                       1, PartN, 8, Ub(coefficients), 1.e-6f, 0);
    Adds(coefficients[32], coefficients[32], args.gateEps, 4);
#endif
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    Store(Gm<float>(args.newPost)[row * 4], coefficients[32], 4);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    C::ComputeHInTile<T>(Ub(coefficients), Ub(residual), D, 0, D, Ub(y), Ub(stats));
    C::ComputeRmsNormFromSquares<T>(Ub(y), Ub(norm), D, args.normEps, Ub(stats), Ub(y));
    if (args.outputMode == 1) {
#if HYPER_DUAL
#if HYPER_RMS0
        if (args.unquantized != 0) {
#endif
        // The IndexPool branch consumes the unmodified BF16 output. Drain
        // this store before Write() compacts its UB input in place.
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        Store(Gm<T>(args.unquantized)[row * D], y, D);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
#if HYPER_RMS0
        }
#endif
#endif
        mx.Write(y, D, Gm<uint8_t>(args.out), row * D, Gm<uint8_t>(args.outScale), row * (D / 32));
    } else {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        Store(Gm<T>(args.out)[row * D], y, D);
#if HYPER_RMS0
        if (args.router != 0) {
            // BF16 has been rounded by the final RMSNorm, as in a separate Cast.
            auto wide = bank[49152].ReinterpretCast<float>();
            Cast(wide, y, RoundMode::CAST_NONE, D);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            Store(Gm<float>(args.router)[row * D], wide, D);
        }
#endif
    }
}

__aicore__ inline void Run(HyperArgs args)
{
#if HYPER_FIXED_ROWS
    // Selected only by a matching launch-time shape guard.
    args.rows = HYPER_FIXED_ROWS;
#endif
    TPipe pipe;
    if ASCEND_IS_AIC {
        if (GetBlockIdx() < Aics) CubePart(args, &pipe);
    }
    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> scratch;
        pipe.InitBuffer(scratch, HYPER_RMS0 ? 157696 : 117760);
        auto bank = scratch.Get<uint8_t>();
        C::MxFp8Output<T> mx;
        mx.Init(&pipe, args.outputMode == 1, D, D);
        if (GetBlockIdx() < 2 * Aics) {
            Produce(args, bank);
        } else {
            Auxiliary(args, bank);
        }
        Join();
        if (GetBlockIdx() >= 2 * Aics) Finish(args, bank, mx);
    }
}
} // namespace Hy

#if HYPER_DUAL || HYPER_RESIDUAL_EARLY || HYPER_FIXED_ROWS != 6 || HYPER_EARLY != 1
#error "A5 28/56 Q6 scheduling contract violated"
#endif
static_assert(sizeof(HyperArgs) == (HYPER_RMS0 ? 176 : 136));
extern "C" __global__ __mix__(1, 2) void hyper_ihc28(HyperArgs args)
{
    Hy::Run(args);
}
