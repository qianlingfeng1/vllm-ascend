// SPDX-License-Identifier: Apache-2.0
// Sparse Q-A. Supply the exact normalized BF16 query to the indexer and
// its matching MXFP8 pair to the projection. Only the A5 BF16 path.
#include "kernel_operator.h"
#include "compute/mega_mhc_pre.h"
#include "compute/mega_mhc_mx_quant.h"
#include "norm_common/reduce_common_regbase.h"

#ifndef HYPER_QUERY_FOLD
#define HYPER_QUERY_FOLD 512
#endif
#ifndef HYPER_QUERY_MX_FOLD
#define HYPER_QUERY_MX_FOLD HYPER_QUERY_FOLD
#endif

#ifndef HYPER_QUERY_KV
#define HYPER_QUERY_KV 0
#endif

struct QueryArgs {
    uint64_t qa, gamma, normalized, quantized, scales, inverse;
    uint32_t rows;
    float epsilon;
#if HYPER_QUERY_KV
    uint64_t kv, gammaK, normalizedK, inverseK;
    uint32_t qStride, kStride;
    float epsilonK;
    uint32_t reserved;
#endif
};

namespace HyQa {
using namespace AscendC;
namespace C = MegaMhc::Compute;
using T = bfloat16_t;
constexpr uint32_t D = 1024;
constexpr uint32_t Groups = D / 32;
constexpr uint32_t QuantSteps = D / 256;

template<typename U>
__aicore__ inline GlobalTensor<U> G(uint64_t ptr)
{
    GlobalTensor<U> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(ptr));
    return t;
}

template<typename U>
__aicore__ inline __ubuf__ U* Ub(LocalTensor<U> t)
{
    return reinterpret_cast<__ubuf__ U*>(t.GetPhyAddr());
}

template<uint32_t Fold, uint32_t Width = D>
__aicore__ inline void Norm(LocalTensor<T> x, LocalTensor<T> gamma, LocalTensor<T> dest,
                             LocalTensor<float> rstd, LocalTensor<uint8_t> bank, float eps)
{
    auto tmp = bank[8192].ReinterpretCast<float>();
    auto squares = bank[8704].ReinterpretCast<float>();
    NormCommon::NormCommonRegbase::CalculateSquareReduceSum<T>(x, squares, tmp, 1, Width, Width, Fold, 8, Width);
    NormCommon::ComputeRstdNewtonRaphson<false, true>(squares, rstd, 1U, eps, 1.0f / float(Width), 64);
    auto src = Ub(x);
    auto g = Ub(gamma);
    auto y = Ub(dest);
    auto scalar = Ub(rstd);
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = C::MaskForCount(64U);
        Reg::RegTensor<T> raw;
        Reg::RegTensor<float> inv, a, b;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, scalar);
        for (uint16_t j = 0; j < static_cast<uint16_t>(Width / 64); ++j) {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(raw, src + j * 64);
            Reg::Cast<float, T, C::kCastInputToFloat>(a, raw, mask);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(raw, g + j * 64);
            Reg::Cast<float, T, C::kCastInputToFloat>(b, raw, mask);
            Reg::Mul(a, a, inv, mask);
            Reg::Mul(a, a, b, mask);
            Reg::Cast<T, float, C::kCastFloatToInput>(raw, a, mask);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(y + j * 64, raw, mask);
        }
    }
}

__aicore__ inline void Run(QueryArgs args)
{
    uint32_t row = GetBlockIdx();
    if (row >= args.rows * (HYPER_QUERY_KV ? 2U : 1U)) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 12544);
    auto bank = scratch.Get<uint8_t>();
    auto x = bank.ReinterpretCast<T>();
    auto gamma = bank[2048].ReinterpretCast<T>();
    auto y = bank[4096].ReinterpretCast<T>();
    auto q = bank[6144];
    auto scales = bank[7168].ReinterpretCast<uint16_t>();
    auto reciprocals = bank[7424].ReinterpretCast<uint16_t>();
    auto maxima = bank[7680].ReinterpretCast<uint16_t>();
    auto rstd = bank[7936].ReinterpretCast<float>();
#if HYPER_QUERY_KV
    // Each pair of projections supplies one 1024-wide Q-A tile and
    // one 512-wide latent KV tile. K-PE remains a view of the input.
    if (row >= args.rows) {
        const uint32_t i = row - args.rows;
        constexpr uint32_t K = 512;
        DataCopy(x, G<T>(args.kv)[i * args.kStride], K);
        DataCopy(gamma, G<T>(args.gammaK), K);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Norm<HYPER_QUERY_KV, K>(x, gamma, y, rstd, bank, args.epsilonK);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(G<T>(args.normalizedK)[i * K], y, K);
        if (args.inverseK != 0) {
            DataCopyExtParams single{1U, 4U, 0U, 0U, 0U};
            DataCopyPad(G<float>(args.inverseK)[i], rstd, single);
        }
        return;
    }
    DataCopy(x, G<T>(args.qa)[row * args.qStride], D);
#else
    DataCopy(x, G<T>(args.qa)[row * D], D);
#endif
    DataCopy(gamma, G<T>(args.gamma), D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate<uint16_t>(maxima, 0, 128);
    Duplicate<uint16_t>(reciprocals, 0, 128);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Norm<HYPER_QUERY_FOLD>(x, gamma, y, rstd, bank, args.epsilon);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(G<T>(args.normalized)[row * D], y, D);
    if (args.inverse != 0) {
        DataCopyExtParams single{1U, 4U, 0U, 0U, 0U};
        DataCopyPad(G<float>(args.inverse)[row], rstd, single);
    }
#if HYPER_QUERY_MX_FOLD != HYPER_QUERY_FOLD
    auto second = bank[9216].ReinterpretCast<T>();
    auto secondRstd = bank[11264].ReinterpretCast<float>();
    Norm<HYPER_QUERY_MX_FOLD>(x, gamma, second, secondRstd, bank, args.epsilon);
    y = second;
#endif
    int64_t restore = GetCtrlSpr<60, 60>();
    SetCtrlSpr<60, 60>(0);
    C::MxQuant::ComputeMaxExpOCP<T>(Ub(y), Ub(maxima), D, QuantSteps);
    C::MxQuant::ComputeScaleOCP<T, fp8_e4m3fn_t>(Ub(maxima), Ub(scales), Ub(reciprocals), Groups, 1);
    C::MxQuant::ComputeData<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT, T, fp8_e4m3fn_t>(
        Ub(y), Ub(reciprocals), reinterpret_cast<__ubuf__ int8_t*>(Ub(q)), D, QuantSteps);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(G<uint8_t>(args.quantized)[row * D], q, D);
    DataCopy(G<uint8_t>(args.scales)[row * Groups], scales.ReinterpretCast<uint8_t>(), Groups);
    SetCtrlSpr<60, 60>(restore);
}
} // namespace HyQa

#ifndef HYPER_QUERY_LIBRARY
#if HYPER_QUERY_KV
extern "C" __global__ __vector__ void hyper_qa_kv(QueryArgs args)
#else
extern "C" __global__ __vector__ void hyper_qa_norm(QueryArgs args)
#endif
{
    HyQa::Run(args);
}
#endif
