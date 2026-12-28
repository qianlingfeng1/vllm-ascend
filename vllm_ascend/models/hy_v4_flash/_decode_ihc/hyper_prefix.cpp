// SPDX-License-Identifier: Apache-2.0
// Standalone iHC prefix. Keep the FP32 projection in its production layout.
#include "kernel_operator.h"
#include "compute/mega_mhc_pre.h"
#include "adv_api/reduce/reduce.h"

#ifndef HYPER_PREFIX_MODE
#define HYPER_PREFIX_MODE 0
#endif
#ifndef HYPER_PREFIX_SPLIT
#define HYPER_PREFIX_SPLIT 8
#endif

struct PrefixArgs {
    uint64_t input, flat, square, mean, inverse;
    uint32_t rows;
    float epsilon;
};

namespace HyPrefix {
using namespace AscendC;
namespace C = MegaMhc::Compute;
using T = bfloat16_t;
constexpr uint32_t K = 12288;
constexpr uint32_t Splits = HYPER_PREFIX_MODE == 0 ? HYPER_PREFIX_SPLIT : 1;
constexpr uint32_t W = K / Splits;
static_assert(W % 64 == 0 && W * Splits == K);

template<typename U>
__aicore__ inline GlobalTensor<U> G(uint64_t ptr)
{
    GlobalTensor<U> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(ptr));
    return g;
}

template<typename U>
__aicore__ inline __ubuf__ U* UB(LocalTensor<U> t)
{
    return reinterpret_cast<__ubuf__ U*>(t.GetPhyAddr());
}

__aicore__ inline void Expand(__ubuf__ T* x, __ubuf__ float* flat, __ubuf__ float* squares)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = C::MaskForCount(64U);
        Reg::RegTensor<float> v, s;
        Reg::RegTensor<T> bits;
        for (uint16_t i = 0; i < static_cast<uint16_t>(W / 64); ++i) {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(bits, x + i * 64);
            Reg::Cast<float, T, C::kCastInputToFloat>(v, bits, mask);
            Reg::StoreAlign(flat + i * 64, v, mask);
            Reg::Mul(s, v, v, mask);
            Reg::StoreAlign(squares + i * 64, s, mask);
        }
    }
}

__aicore__ inline void Finish(__ubuf__ float* sum, __ubuf__ float* mean, __ubuf__ float* inv, float eps)
{
    __VEC_SCOPE__
    {
        static constexpr Reg::DivSpecificMode mode = {Reg::MaskMergeMode::ZEROING, true};
        Reg::MaskReg mask = C::MaskForCount(1U);
        Reg::RegTensor<float> x, v, one;
        Reg::LoadAlign(x, sum);
        Reg::Muls(x, x, 1.f / float(K), mask);
        Reg::Store<float>(mean, x, 1);
        Reg::Adds(v, x, eps, mask);
        Reg::Sqrt(v, v, mask);
        Reg::Duplicate(one, 1.f, mask);
        Reg::Div<float, &mode>(v, one, v, mask);
        Reg::Store<float>(inv, v, 1);
    }
}

__aicore__ inline void Run(const PrefixArgs& args)
{
    uint32_t block = GetBlockIdx();
    if (block >= args.rows * Splits) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, W * 10 + 4096);
    auto bank = storage.Get<uint8_t>();
    auto x = bank.ReinterpretCast<T>();
    auto flat = bank[W * 2].ReinterpretCast<float>();
    auto squares = bank[W * 6].ReinterpretCast<float>();
    DataCopy(x, G<T>(args.input)[block * W], W);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Expand(UB(x), UB(flat), UB(squares));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(G<float>(args.flat)[block * W], flat, W);
#if HYPER_PREFIX_MODE == 0
    DataCopy(G<float>(args.square)[block * W], squares, W);
#else
    auto sum = bank[W * 10].ReinterpretCast<float>();
    auto mean = sum[64];
    auto inverse = sum[128];
    uint32_t shape[] = {1U, W};
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(sum, squares, shape, false);
    Finish(UB(sum), UB(mean), UB(inverse), args.epsilon);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopyExtParams single{1U, 4U, 0U, 0U, 0U};
    if (args.mean != 0) DataCopyPad(G<float>(args.mean)[block], mean, single);
    DataCopyPad(G<float>(args.inverse)[block], inverse, single);
#endif
}
} // namespace HyPrefix

#ifndef HYPER_PREFIX_LIBRARY
extern "C" __global__ __vector__ void hyper_ihc_prefix(PrefixArgs args)
{
    HyPrefix::Run(args);
}
#endif
