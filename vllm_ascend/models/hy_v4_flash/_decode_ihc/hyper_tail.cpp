// SPDX-License-Identifier: Apache-2.0
// Standalone attention iHC pre after an Engram layer. Never changes the
// FP32 inverse RMS method or GEMM used to produce the original eight mixes.
#define HYPER_QUERY_LIBRARY 1
#include "hyper_query.cpp"
#ifndef HYPER_ADD_ORDER
#define HYPER_ADD_ORDER 0
#endif

#ifndef HYPER_TAIL_MEAN
#define HYPER_TAIL_MEAN 0
#endif

struct TailArgs {
    uint64_t x, preOrMix, postOrInv, scales, bias, gamma;
    uint64_t output, gate, weighted, bf16, rstd, probability;
    uint32_t rows;
    float epsNorm, epsGate, magnitude;
#if HYPER_TAIL_MEAN
    uint64_t debugInverse;
    float epsHC;
    uint32_t reserved;
#endif
};

namespace HyTail {
using namespace AscendC;
using HyQa::G;
using HyQa::Ub;
using T = bfloat16_t;
namespace C = MegaMhc::Compute;
constexpr uint32_t Width = 3072;

template<typename U>
__aicore__ inline void LoadRow(LocalTensor<U> to, GlobalTensor<U> from, uint32_t count)
{
    DataCopyExtParams p{1U, count * static_cast<uint32_t>(sizeof(U)), 0U, 0U, 0U};
    DataCopyPadExtParams<U> pad{false, 0, 0, 0};
    DataCopyPad(to, from, p, pad);
}

template<typename U>
__aicore__ inline void StoreRow(GlobalTensor<U> to, LocalTensor<U> from, uint32_t count)
{
    DataCopyExtParams p{1U, count * static_cast<uint32_t>(sizeof(U)), 0U, 0U, 0U};
    DataCopyPad(to, from, p);
}

__aicore__ inline void Sigmoid(__ubuf__ float* mix, __ubuf__ float* inverse, __ubuf__ float* scales,
                                __ubuf__ float* bias, __ubuf__ float* pre, __ubuf__ float* post,
                                float epsHC)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = C::MaskForCount(8U);
        Reg::MaskReg four = C::MaskForCount(4U);
        Reg::RegTensor<float> orig, inv, sa, sb, scale, offset, logits, exp, one, gates, back;
        Reg::RegTensor<uint32_t> offsets, idx;
        Reg::LoadAlign(orig, mix);
        Reg::LoadAlign(offset, bias);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, inverse);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(sa, scales);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(sb, scales + 1);
        Reg::Select(scale, sa, sb, four);
        Reg::Duplicate(one, 1.f, mask);
#if HYPER_TAIL_MEAN
        static constexpr Reg::DivSpecificMode divMode = {Reg::MaskMergeMode::ZEROING, true};
        Reg::Adds(inv, inv, epsHC, mask);
        Reg::Sqrt(inv, inv, mask);
        Reg::Div<float, &divMode>(inv, one, inv, mask);
        Reg::Store<float>(inverse, inv, 1);
#endif
        Reg::Mul(logits, orig, inv, mask);
        Reg::Mul(logits, logits, scale, mask);
        Reg::Add(logits, logits, offset, mask);
        Reg::Muls(logits, logits, -1.f, mask);
        Reg::Exp(exp, logits, mask);
        Reg::Add(exp, exp, one, mask);
        Reg::Div(gates, one, exp, mask);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(offsets), 0);
        Reg::Adds(idx, offsets, 4U, four);
        Reg::Gather(back, gates, idx);
        Reg::Store<float>(post, back, 4);
        Reg::Store<float>(pre, gates, 4);
    }
}

__aicore__ inline void Weighted(__ubuf__ T* x, __ubuf__ float* pre, __ubuf__ float* post,
                                 __ubuf__ float* newGate, __ubuf__ T* bf16, __ubuf__ float* debug,
                                 float eps, float magnitude, uint16_t diagnostic)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = C::MaskForCount(64U);
        Reg::MaskReg four = C::MaskForCount(4U);
        Reg::RegTensor<float> g0, g1, g2, g3, p, a, b, c, d;
        Reg::RegTensor<T> tmp;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g0, pre);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g1, pre + 1);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g2, pre + 2);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g3, pre + 3);
        Reg::Adds(g0, g0, eps, mask);
        Reg::Adds(g1, g1, eps, mask);
        Reg::Adds(g2, g2, eps, mask);
        Reg::Adds(g3, g3, eps, mask);
        Reg::LoadAlign(p, post);
        Reg::Muls(p, p, magnitude, four);
        Reg::Adds(p, p, eps, four);
        Reg::Store<float>(newGate, p, 4);
        for (uint16_t j = 0; j < static_cast<uint16_t>(Width / 64); ++j) {
            auto row = x + j * 64;
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(tmp, row);
            Reg::Cast<float, T, C::kCastInputToFloat>(a, tmp, mask);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(tmp, row + Width);
            Reg::Cast<float, T, C::kCastInputToFloat>(b, tmp, mask);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(tmp, row + 2 * Width);
            Reg::Cast<float, T, C::kCastInputToFloat>(c, tmp, mask);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(tmp, row + 3 * Width);
            Reg::Cast<float, T, C::kCastInputToFloat>(d, tmp, mask);
            Reg::Mul(a, a, g0, mask);
            Reg::Mul(b, b, g1, mask);
            Reg::Mul(c, c, g2, mask);
            Reg::Mul(d, d, g3, mask);
#if HYPER_ADD_ORDER == 0
            Reg::Add(a, a, b, mask);
            Reg::Add(a, a, c, mask);
            Reg::Add(a, a, d, mask);
#elif HYPER_ADD_ORDER == 1
            Reg::Add(a, a, b, mask);
            Reg::Add(c, c, d, mask);
            Reg::Add(a, a, c, mask);
#elif HYPER_ADD_ORDER == 2
            Reg::Add(a, a, c, mask);
            Reg::Add(b, b, d, mask);
            Reg::Add(a, a, b, mask);
#else
#error Unsupported add order
#endif
            if (diagnostic != 0) Reg::Store<float>(debug + j * 64, a, 64);
            Reg::Cast<T, float, C::kCastFloatToInput>(tmp, a, mask);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(bf16 + j * 64, tmp, mask);
        }
    }
}

__aicore__ inline void Run(const TailArgs& args)
{
    uint32_t row = GetBlockIdx();
    if (row >= args.rows) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 71680);
    auto bank = scratch.Get<uint8_t>();
    auto x = bank.ReinterpretCast<T>();
    auto gamma = bank[24576].ReinterpretCast<T>();
    auto mid = bank[30720].ReinterpretCast<T>();
    auto norm = bank[36864].ReinterpretCast<T>();
    auto debug = bank[43008].ReinterpretCast<float>();
    auto m = bank[55296].ReinterpretCast<float>();
    auto inv = m[64], alpha = m[128], beta = m[192];
    auto pre = m[256], post = m[320], gate = m[384], rstd = m[448];
    DataCopy(x, G<T>(args.x)[row * 4 * Width], Width * 4);
    DataCopy(gamma, G<T>(args.gamma), Width);
    if (args.scales != 0) {
        DataCopy(m, G<float>(args.preOrMix)[row * 8], 8);
        LoadRow(inv, G<float>(args.postOrInv)[row], 1);
        LoadRow(alpha, G<float>(args.scales), 2);
        DataCopy(beta, G<float>(args.bias), 8);
    } else {
        LoadRow(pre, G<float>(args.preOrMix)[row * 4], 4);
        LoadRow(post, G<float>(args.postOrInv)[row * 4], 4);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#if HYPER_TAIL_MEAN
    Sigmoid(Ub(m), Ub(inv), Ub(alpha), Ub(beta), Ub(pre), Ub(post), args.epsHC);
#else
    if (args.scales != 0) Sigmoid(Ub(m), Ub(inv), Ub(alpha), Ub(beta), Ub(pre), Ub(post), 0.f);
#endif
    Weighted(Ub(x), Ub(pre), Ub(post), Ub(gate), Ub(mid), Ub(debug), args.epsGate, args.magnitude,
             static_cast<uint16_t>(args.weighted != 0));
    HyQa::Norm<2048, Width>(mid, gamma, norm, rstd, bank[57344], args.epsNorm);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(G<T>(args.output)[row * Width], norm, Width);
    StoreRow(G<float>(args.gate)[row * 4], gate, 4);
    if (args.weighted != 0) {
        DataCopy(G<float>(args.weighted)[row * Width], debug, Width);
        DataCopy(G<T>(args.bf16)[row * Width], mid, Width);
        StoreRow(G<float>(args.rstd)[row], rstd, 1);
#if HYPER_TAIL_MEAN
        StoreRow(G<float>(args.debugInverse)[row], inv, 1);
#endif
        StoreRow(G<float>(args.probability)[row * 8], pre, 4);
        StoreRow(G<float>(args.probability)[row * 8 + 4], post, 4);
    }
}
} // namespace HyTail

#if HYPER_TAIL_MEAN
extern "C" __global__ __vector__ void hyper_ihc_mean_tail(TailArgs args)
#else
extern "C" __global__ __vector__ void hyper_ihc_tail(TailArgs args)
#endif
{
    HyTail::Run(args);
}
