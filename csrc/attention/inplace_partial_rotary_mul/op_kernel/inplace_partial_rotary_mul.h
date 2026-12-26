/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file inplace_partial_rotary_mul.h
 * \brief Roofline-optimized A3 InplacePartialRotaryMulABA (L2 bypass for >96MB strided tensors,
 *        true double-buffered pipeline, aligned DataCopy, zero-Gather 32-bit Shift+Or swap,
 *        pre-negated sin, zero-division Decode fast path).
 */
#ifndef INPLACE_PARITAL_ROTARY_MUL_H
#define INPLACE_PARITAL_ROTARY_MUL_H

#include "kernel_operator.h"

namespace InplacePartialRotaryMul {
using namespace AscendC;

template <typename T, bool isBrc, typename R = T>
class InplacePartialRotaryMulABA {
public:
    __aicore__ inline InplacePartialRotaryMulABA() {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR r1, GM_ADDR r2, GM_ADDR y, GM_ADDR workspace,
        const RopeRegbaseTilingData *tilingData, TPipe *pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInX(LocalTensor<T> &xUb, int64_t blockCount, int64_t gmOffset, int64_t ubOffset);
    __aicore__ inline void CopyInR(LocalTensor<R> &rUb, GlobalTensor<R> &rGm, int64_t totalElems, int64_t gmOffset, int64_t ubOffset);
    __aicore__ inline void CopyOutY(LocalTensor<T> &yUb, int64_t blockCount, int64_t gmOffset);
    __aicore__ inline void SetGatherSrcOffset(LocalTensor<int32_t> &idsUb, int64_t count);
    __aicore__ inline void ComputeMul(LocalTensor<float> &dstUb, LocalTensor<float> &src0Ub, LocalTensor<float> &src1Ub,
                                      int64_t onceA, int64_t numHead, int64_t headDim);
    __aicore__ inline void InterleavedInversion(int64_t count, LocalTensor<float> &ub, bool negateSin);
    __aicore__ inline void CopyInStep(int64_t xGmOff, int64_t rGmOff, int64_t curToks);
    __aicore__ inline void ComputeStep16(int64_t curToks, LocalTensor<float> &xFp32, LocalTensor<float> &yFp32);
    __aicore__ inline void ComputeStep32(int64_t curToks, LocalTensor<uint32_t> &idsUbUint32);
    __aicore__ inline void CopyOutStep(int64_t xGmOff, int64_t curToks);

    TPipe* pipe_ = nullptr;
    const RopeRegbaseTilingData* tiling_ = nullptr;
    int32_t blockIdx_ = 0;

    int64_t ropeUbOffset_ = 0;
    int64_t count_ = 0;
    int64_t rElemsPerTok_ = 0;
    int64_t ysCount_ = 0;

    int64_t usedCoreNum_ = 0;
    int64_t numHead_ = 0;
    int64_t headDim_ = 0;
    int64_t allHeadDim_ = 0;
    int64_t blockFactor_ = 0;
    int64_t start_ = 0;
    int64_t coreTokens_ = 0;
    int64_t chunkTokens_ = 1;
    int64_t workHalfFloats_ = 0;
    bool negateSin_ = false;
    bool useAlignedCopyX_ = false;
    bool useAlignedCopyR_ = false;
    uint16_t xBlockLenBlk_ = 0;
    uint16_t xStrideBlk_ = 0;

    static constexpr int32_t ONE_BLOCK_SIZE = 32;
    static constexpr int32_t QUE_DEPTH = 2;

    GlobalTensor<T> xGm_;
    GlobalTensor<R> r1Gm_;
    GlobalTensor<R> r2Gm_;
    GlobalTensor<T> yGm_;

    TQue<QuePosition::VECIN, QUE_DEPTH> xQue_;
    TQue<QuePosition::VECIN, QUE_DEPTH> r1Que_;
    TQue<QuePosition::VECIN, QUE_DEPTH> r2Que_;
    TQue<QuePosition::VECOUT, QUE_DEPTH> yQue_;
    TBuf<QuePosition::VECCALC> workBuf_;
    TBuf<QuePosition::VECCALC> idsBuf_;

    DataCopyPadExtParams<T> dataCopyPadParams_{false, 0, 0, 0};
    DataCopyPadExtParams<R> dataCopyRPadParams_{false, 0, 0, 0};
};

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::Init(
    GM_ADDR x, GM_ADDR r1, GM_ADDR r2, GM_ADDR y, GM_ADDR workspace,
    const RopeRegbaseTilingData *tilingData, TPipe *pipe)
{
    blockIdx_ = GetBlockIdx();
    tiling_ = tilingData;
    pipe_ = pipe;
    usedCoreNum_ = tiling_->usedCoreNum;
    if (unlikely(blockIdx_ >= usedCoreNum_)) {
        return;
    }

    numHead_ = tiling_->numHead;
    headDim_ = tiling_->headDim;
    allHeadDim_ = tiling_->allHeadDim;
    blockFactor_ = tiling_->blockFactor;
    start_ = tiling_->start;
    negateSin_ = (tiling_->negateSin != 0);

    int64_t ubLoopTimes = (blockIdx_ == usedCoreNum_ - 1) ? tiling_->coreTUbLoopTime : tiling_->coreBUbLoopTime;
    int64_t ubLoopTailNum = (blockIdx_ == usedCoreNum_ - 1) ? tiling_->coreTUbLoopTail : tiling_->coreBUbLoopTail;
    coreTokens_ = (ubLoopTimes > 0) ? ((ubLoopTimes - 1) * tiling_->ubFactor + ubLoopTailNum) : 0;
    if (unlikely(coreTokens_ <= 0)) {
        return;
    }

    count_ = numHead_ * headDim_;
    rElemsPerTok_ = isBrc ? headDim_ : count_;
    ysCount_ = numHead_ * allHeadDim_;

    xGm_.SetGlobalBuffer((__gm__ T *)x);
    r1Gm_.SetGlobalBuffer((__gm__ R *)r1);
    r2Gm_.SetGlobalBuffer((__gm__ R *)r2);
    yGm_.SetGlobalBuffer((__gm__ T *)y);

    // Bypass 512B L2 cacheline RFO/writeback amplification when strided partial tensor exceeds
    // half-L2 set capacity (>96MB with stride >= 2x rotary slice, e.g. 4096x64x512 = 268MB)!
    // Keeps L2 caching enabled for L2-resident tensors (<=96MB, e.g. 4096x32x128 = 33MB, 512x64x512 = 33MB).
    int64_t estTotalBytes = usedCoreNum_ * blockFactor_ * ysCount_ * static_cast<int64_t>(sizeof(T));
    if (allHeadDim_ >= (headDim_ * 4) && estTotalBytes > (96LL * 1024LL * 1024LL)) {
        xGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        yGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    // Check 32B-aligned native DataCopy eligibility
    int64_t xRowBytes = headDim_ * static_cast<int64_t>(sizeof(T));
    int64_t xGapBytes = (allHeadDim_ - headDim_) * static_cast<int64_t>(sizeof(T));
    if (likely((xRowBytes & 31) == 0 && (xGapBytes & 31) == 0 && xGapBytes >= 0 &&
               (xGapBytes >> 5) <= 65535 && (xRowBytes >> 5) <= 65535)) {
        useAlignedCopyX_ = true;
        xBlockLenBlk_ = static_cast<uint16_t>(xRowBytes >> 5);
        xStrideBlk_ = static_cast<uint16_t>(xGapBytes >> 5);
    }
    int64_t rRowBytes = rElemsPerTok_ * static_cast<int64_t>(sizeof(R));
    if (likely((rRowBytes & 31) == 0)) {
        useAlignedCopyR_ = true;
    }

    constexpr int64_t UB_BUDGET = 188416; // 184 KB (safe margin inside 192KB UB)
    if constexpr (sizeof(T) == 2) {
        // Ultra-lean zero-division fast path for single-token cores (Decode T <= 40, e.g. T=6 / T=32!)
        if (coreTokens_ == 1) {
            chunkTokens_ = 1;
            int64_t xSlotBytes = ((count_ * 2 + 31) & ~31LL);
            int64_t rSlotBytes = ((rElemsPerTok_ * 4 + 31) & ~31LL);
            workHalfFloats_ = ((count_ + 7) & ~7LL);
            pipe_->InitBuffer(xQue_, 1, xSlotBytes);
            pipe_->InitBuffer(yQue_, 1, xSlotBytes);
            pipe_->InitBuffer(r1Que_, 1, rSlotBytes);
            pipe_->InitBuffer(r2Que_, 1, rSlotBytes);
            pipe_->InitBuffer(workBuf_, workHalfFloats_ * 8); // [xFp32 | yFp32] in 1 TBuf!
            if constexpr (sizeof(R) != sizeof(float)) {
                ropeUbOffset_ = rElemsPerTok_;
            }
            return;
        }

        // Note: A3 host tiling (inplace_partial_rotary_mul_a3_tiling.cpp:475,566,404) guarantees
        // headDim_ % 16 == 0 (so xTotal % 16 == 0 and swpU32 byte offset 2*xTotal is 32B-aligned)
        // and 20*count_ + 16*headDim_ <= 192KB. Still guard bufNum=1 if perTokBytes > UB_BUDGET.
        int64_t perTokBytes = 16 * count_ + 16 * rElemsPerTok_;
        int64_t bufNum16 = (perTokBytes > UB_BUDGET) ? 1 : QUE_DEPTH;
        chunkTokens_ = (perTokBytes > 0 && bufNum16 == QUE_DEPTH) ? (UB_BUDGET / perTokBytes) : 1;
        if (chunkTokens_ < 1) chunkTokens_ = 1;
        if (chunkTokens_ > coreTokens_) chunkTokens_ = coreTokens_;
        int64_t maxBlkTok = (numHead_ > 0) ? (4095 / numHead_) : chunkTokens_;
        if (maxBlkTok < 1) maxBlkTok = 1;
        if (chunkTokens_ > maxBlkTok) chunkTokens_ = maxBlkTok;
        if (chunkTokens_ >= coreTokens_) {
            chunkTokens_ = (coreTokens_ + 1) >> 1;
        }

        int64_t xSlotBytes = ((chunkTokens_ * count_ * 2 + 31) & ~31LL);
        int64_t rSlotBytes = ((chunkTokens_ * rElemsPerTok_ * 4 + 31) & ~31LL);
        workHalfFloats_ = ((chunkTokens_ * count_ + 7) & ~7LL);
        pipe_->InitBuffer(xQue_, bufNum16, xSlotBytes);
        pipe_->InitBuffer(yQue_, bufNum16, xSlotBytes);
        pipe_->InitBuffer(r1Que_, bufNum16, rSlotBytes);
        pipe_->InitBuffer(r2Que_, bufNum16, rSlotBytes);
        pipe_->InitBuffer(workBuf_, workHalfFloats_ * 8);
        if constexpr (sizeof(R) != sizeof(float)) {
            ropeUbOffset_ = chunkTokens_ * rElemsPerTok_;
        }
    } else {
        int64_t idsBytes = ((count_ * 4 + 31) & ~31LL);
        int64_t perTokBytes2 = (2 * QUE_DEPTH * 4) * count_ + (2 * QUE_DEPTH * 4) * rElemsPerTok_;
        int64_t bufNum = (coreTokens_ == 1 || (perTokBytes2 + idsBytes) > UB_BUDGET) ? 1 : QUE_DEPTH;
        if (coreTokens_ == 1 || bufNum == 1) {
            chunkTokens_ = 1;
        } else {
            int64_t perTokBytes = perTokBytes2;
            chunkTokens_ = (perTokBytes > 0) ? ((UB_BUDGET - idsBytes) / perTokBytes) : 1;
            if (chunkTokens_ < 1) chunkTokens_ = 1;
            if (chunkTokens_ > coreTokens_) chunkTokens_ = coreTokens_;
            int64_t maxBlkTok = (numHead_ > 0) ? (4095 / numHead_) : chunkTokens_;
            if (maxBlkTok < 1) maxBlkTok = 1;
            if (chunkTokens_ > maxBlkTok) chunkTokens_ = maxBlkTok;
        }
        int64_t xSlotBytes = ((chunkTokens_ * count_ * 4 + 31) & ~31LL);
        int64_t rSlotBytes = ((chunkTokens_ * rElemsPerTok_ * 4 + 31) & ~31LL);
        pipe_->InitBuffer(xQue_, bufNum, xSlotBytes);
        pipe_->InitBuffer(yQue_, bufNum, xSlotBytes);
        pipe_->InitBuffer(r1Que_, bufNum, rSlotBytes);
        pipe_->InitBuffer(r2Que_, bufNum, rSlotBytes);
        pipe_->InitBuffer(idsBuf_, idsBytes);
        if constexpr (sizeof(R) != sizeof(float)) {
            ropeUbOffset_ = chunkTokens_ * rElemsPerTok_;
        }
    }
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::CopyInX(
    LocalTensor<T> &xUb, int64_t blockCount, int64_t gmOffset, int64_t ubOffset)
{
    if (likely(useAlignedCopyX_)) {
        DataCopyParams p;
        p.blockCount = static_cast<uint16_t>(blockCount);
        p.blockLen = xBlockLenBlk_;
        p.srcStride = xStrideBlk_;
        p.dstStride = 0;
        DataCopy(xUb[ubOffset], xGm_[gmOffset], p);
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(blockCount);
        copyParams.blockLen = static_cast<uint32_t>(headDim_ * sizeof(T));
        copyParams.srcStride = static_cast<uint32_t>((allHeadDim_ - headDim_) * sizeof(T));
        copyParams.dstStride = 0;
        DataCopyPad(xUb[ubOffset], xGm_[gmOffset], copyParams, dataCopyPadParams_);
    }
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::CopyInR(
    LocalTensor<R> &rUb, GlobalTensor<R> &rGm, int64_t totalElems, int64_t gmOffset, int64_t ubOffset)
{
    if (likely(useAlignedCopyR_)) {
        DataCopy(rUb[ubOffset], rGm[gmOffset], static_cast<uint32_t>(totalElems));
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(totalElems * sizeof(R));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(rUb[ubOffset], rGm[gmOffset], copyParams, dataCopyRPadParams_);
    }
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::CopyOutY(
    LocalTensor<T> &yUb, int64_t blockCount, int64_t gmOffset)
{
    if (likely(useAlignedCopyX_)) {
        DataCopyParams p;
        p.blockCount = static_cast<uint16_t>(blockCount);
        p.blockLen = xBlockLenBlk_;
        p.srcStride = 0;
        p.dstStride = xStrideBlk_;
        DataCopy(yGm_[gmOffset], yUb, p);
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(blockCount);
        copyParams.blockLen = static_cast<uint32_t>(headDim_ * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = static_cast<uint32_t>((allHeadDim_ - headDim_) * sizeof(T));
        DataCopyPad(yGm_[gmOffset], yUb, copyParams);
    }
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::SetGatherSrcOffset(
    LocalTensor<int32_t> &idsUb, int64_t count)
{
    for (int32_t i = 0; i < 8; ++i) {
        idsUb.SetValue(i, i ^ 1);
    }
    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
    int32_t scalarValue = 8;
    while (scalarValue < count) {
        int32_t nextValue = scalarValue * 2;
        if (nextValue < count) {
            Adds(idsUb[scalarValue], idsUb, scalarValue, scalarValue);
        } else {
            Adds(idsUb[scalarValue], idsUb, scalarValue, static_cast<int32_t>(count - scalarValue));
            break;
        }
        scalarValue = nextValue;
    }
    Muls(idsUb, idsUb, 4, static_cast<int32_t>(count));
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::ComputeMul(
    LocalTensor<float> &dstUb, LocalTensor<float> &src0Ub, LocalTensor<float> &src1Ub,
    int64_t onceA, int64_t numHead, int64_t headDim)
{
    int64_t count = numHead * headDim;
    if constexpr (!isBrc) {
        Mul(dstUb, src0Ub, src1Ub, static_cast<int32_t>(onceA * count));
    } else if (numHead == 1) {
        Mul(dstUb, src0Ub, src1Ub, static_cast<int32_t>(onceA * headDim));
    } else if (likely(headDim <= 64)) {
        BinaryRepeatParams rp;
        rp.dstBlkStride = 1;
        rp.src0BlkStride = 1;
        rp.src1BlkStride = 1;
        rp.dstRepStride = static_cast<uint8_t>(headDim >> 3);
        rp.src0RepStride = static_cast<uint8_t>(headDim >> 3);
        rp.src1RepStride = 0;
        uint64_t mask = static_cast<uint64_t>(headDim);
        if (likely(numHead <= 255)) {
            uint8_t rep = static_cast<uint8_t>(numHead);
            int64_t xOff = 0;
            int64_t rOff = 0;
            for (int64_t j = 0; j < onceA; ++j) {
                Mul(dstUb[xOff], src0Ub[xOff], src1Ub[rOff], mask, rep, rp);
                xOff += count;
                rOff += headDim;
            }
        } else {
            for (int64_t j = 0; j < onceA; ++j) {
                int64_t remH = numHead;
                int64_t hOff = 0;
                while (remH > 0) {
                    uint8_t curH = (remH > 255) ? 255 : static_cast<uint8_t>(remH);
                    Mul(dstUb[j * count + hOff], src0Ub[j * count + hOff], src1Ub[j * headDim], mask, curH, rp);
                    hOff += static_cast<int64_t>(curH) * headDim;
                    remH -= curH;
                }
            }
        }
    } else {
        for (int64_t j = 0; j < onceA; ++j) {
            for (int64_t jj = 0; jj < numHead; ++jj) {
                Mul(dstUb[j * count + jj * headDim], src0Ub[j * count + jj * headDim],
                    src1Ub[j * headDim], static_cast<int32_t>(headDim));
            }
        }
    }
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::InterleavedInversion(
    int64_t count, LocalTensor<float> &ub, bool negateSin)
{
    uint64_t fullMask = negateSin ? 0xAAAAAAAAAAAAAAAAULL : 0x5555555555555555ULL;
    SetMaskNorm();
    int64_t repeatTimes = count >> 6;
    int64_t remain = count & 63;
    if (likely(repeatTimes > 0)) {
        SetVectorMask<float, MaskMode::NORMAL>(0, fullMask);
        if (likely(repeatTimes <= 255)) {
            Muls<float, false>(ub, ub, -1.0f, MASK_PLACEHOLDER, static_cast<uint8_t>(repeatTimes), {1, 1, 8, 8});
        } else {
            int64_t remRep = repeatTimes;
            int64_t off = 0;
            while (remRep > 0) {
                uint8_t curRep = (remRep > 255) ? 255 : static_cast<uint8_t>(remRep);
                Muls<float, false>(ub[off], ub[off], -1.0f, MASK_PLACEHOLDER, curRep, {1, 1, 8, 8});
                off += static_cast<int64_t>(curRep) * 64;
                remRep -= curRep;
            }
        }
    }
    if (unlikely(remain != 0)) {
        uint64_t tailMask = negateSin ? 0xAAULL : 0x55ULL;
        uint8_t tailTimes = static_cast<uint8_t>(remain >> 3);
        SetVectorMask<float, MaskMode::NORMAL>(0, tailMask);
        Muls<float, false>(ub[repeatTimes << 6], ub[repeatTimes << 6], -1.0f, MASK_PLACEHOLDER,
                           tailTimes, {1, 1, 1, 1});
    }
    ResetMask();
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::CopyInStep(int64_t xGmOff, int64_t rGmOff, int64_t curToks)
{
    LocalTensor<T> xUb = xQue_.AllocTensor<T>();
    CopyInX(xUb, curToks * numHead_, xGmOff, 0);
    xQue_.EnQue<T>(xUb);

    int64_t rTotal = curToks * rElemsPerTok_;
    LocalTensor<R> r1Ub = r1Que_.AllocTensor<R>();
    CopyInR(r1Ub, r1Gm_, rTotal, rGmOff, ropeUbOffset_);
    r1Que_.EnQue<R>(r1Ub);

    LocalTensor<R> r2Ub = r2Que_.AllocTensor<R>();
    CopyInR(r2Ub, r2Gm_, rTotal, rGmOff, ropeUbOffset_);
    r2Que_.EnQue<R>(r2Ub);
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::ComputeStep16(
    int64_t curToks, LocalTensor<float> &xFp32, LocalTensor<float> &yFp32)
{
    int64_t xTotal = curToks * count_;
    int64_t rTotal = curToks * rElemsPerTok_;

    LocalTensor<T> xUb = xQue_.DeQue<T>();
    LocalTensor<R> r1Ub = r1Que_.DeQue<R>();
    LocalTensor<R> r2Ub = r2Que_.DeQue<R>();

    LocalTensor<float> r1Fp32 = r1Ub.template ReinterpretCast<float>();
    LocalTensor<float> r2Fp32 = r2Ub.template ReinterpretCast<float>();

    if constexpr (sizeof(R) != sizeof(float)) {
        Cast(r1Fp32, r1Ub[ropeUbOffset_], RoundMode::CAST_NONE, static_cast<int32_t>(rTotal));
        Cast(r2Fp32, r2Ub[ropeUbOffset_], RoundMode::CAST_NONE, static_cast<int32_t>(rTotal));
    }
    InterleavedInversion(rTotal, r2Fp32, negateSin_);

    // 1. Cast x -> FP32 and compute y = x * cos
    Cast(xFp32, xUb, RoundMode::CAST_NONE, static_cast<int32_t>(xTotal));
    ComputeMul(yFp32, xFp32, r1Fp32, curToks, numHead_, headDim_);
    r1Que_.FreeTensor(r1Ub);

    // 2. Swap even/odd pairs of 16-bit xUb via 32-bit Shift+Or (128 elems/repeat, ZERO Gather!)
    LocalTensor<uint32_t> xU32 = xUb.template ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> tmpU32 = xFp32.template ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> swpU32 = tmpU32[xTotal >> 1];
    ShiftLeft(tmpU32, xU32, static_cast<uint32_t>(16U), static_cast<int32_t>(xTotal >> 1));
    ShiftRight(swpU32, xU32, static_cast<uint32_t>(16U), static_cast<int32_t>(xTotal >> 1));
    xQue_.FreeTensor(xUb);

    LocalTensor<uint16_t> tmpU16 = tmpU32.template ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> swpU16 = swpU32.template ReinterpretCast<uint16_t>();
    Or(swpU16, swpU16, tmpU16, static_cast<int32_t>(xTotal));

    // 3. Cast swapped x (upper half) -> FP32, multiply by pre-negated sin, add to y, cast -> T
    LocalTensor<T> swpT = swpU32.template ReinterpretCast<T>();
    Cast(xFp32, swpT, RoundMode::CAST_NONE, static_cast<int32_t>(xTotal));
    ComputeMul(xFp32, xFp32, r2Fp32, curToks, numHead_, headDim_);
    r2Que_.FreeTensor(r2Ub);

    Add(yFp32, yFp32, xFp32, static_cast<int32_t>(xTotal));

    LocalTensor<T> yUb = yQue_.AllocTensor<T>();
    Cast(yUb, yFp32, RoundMode::CAST_RINT, static_cast<int32_t>(xTotal));
    yQue_.EnQue<T>(yUb);
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::ComputeStep32(
    int64_t curToks, LocalTensor<uint32_t> &idsUbUint32)
{
    int64_t xTotal = curToks * count_;
    int64_t rTotal = curToks * rElemsPerTok_;

    LocalTensor<T> xUb = xQue_.DeQue<T>();
    LocalTensor<R> r1Ub = r1Que_.DeQue<R>();
    LocalTensor<R> r2Ub = r2Que_.DeQue<R>();

    LocalTensor<float> xFp32 = xUb.template ReinterpretCast<float>();
    LocalTensor<float> r1Fp32 = r1Ub.template ReinterpretCast<float>();
    LocalTensor<float> r2Fp32 = r2Ub.template ReinterpretCast<float>();

    if constexpr (sizeof(R) != sizeof(float)) {
        Cast(r1Fp32, r1Ub[ropeUbOffset_], RoundMode::CAST_NONE, static_cast<int32_t>(rTotal));
        Cast(r2Fp32, r2Ub[ropeUbOffset_], RoundMode::CAST_NONE, static_cast<int32_t>(rTotal));
    }
    InterleavedInversion(rTotal, r2Fp32, negateSin_);

    LocalTensor<T> yUb = yQue_.AllocTensor<T>();
    LocalTensor<float> yFp32 = yUb.template ReinterpretCast<float>();
    ComputeMul(yFp32, xFp32, r1Fp32, curToks, numHead_, headDim_);
    r1Que_.FreeTensor(r1Ub);

    for (int64_t k = 0; k < curToks; ++k) {
        Gather(xFp32[k * count_], xFp32[k * count_], idsUbUint32, uint32_t(0), static_cast<uint32_t>(count_));
    }
    ComputeMul(xFp32, xFp32, r2Fp32, curToks, numHead_, headDim_);
    r2Que_.FreeTensor(r2Ub);

    Add(yFp32, yFp32, xFp32, static_cast<int32_t>(xTotal));
    xQue_.FreeTensor(xUb);
    yQue_.EnQue<T>(yUb);
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::CopyOutStep(int64_t xGmOff, int64_t curToks)
{
    LocalTensor<T> yUb = yQue_.DeQue<T>();
    CopyOutY(yUb, curToks * numHead_, xGmOff);
    yQue_.FreeTensor(yUb);
}

template <typename T, bool isBrc, typename R>
__aicore__ inline void InplacePartialRotaryMulABA<T, isBrc, R>::Process()
{
    if (unlikely(blockIdx_ >= usedCoreNum_ || coreTokens_ <= 0)) {
        return;
    }

    int64_t xBaseOff = blockIdx_ * blockFactor_ * ysCount_ + start_;
    int64_t rBaseOff = blockIdx_ * blockFactor_ * rElemsPerTok_;

    if constexpr (sizeof(T) == 2) {
        LocalTensor<float> workAll = workBuf_.Get<float>();
        LocalTensor<float> xFp32 = workAll;
        LocalTensor<float> yFp32 = workAll[workHalfFloats_];

        // Ultra-lean single-token fast path (Decode T <= 40: ZERO divisions, ZERO loop overhead!)
        if (coreTokens_ == 1) {
            CopyInStep(xBaseOff, rBaseOff, 1);
            ComputeStep16(1, xFp32, yFp32);
            CopyOutStep(xBaseOff, 1);
            return;
        }

        int64_t stepX = chunkTokens_ * ysCount_;
        int64_t stepR = chunkTokens_ * rElemsPerTok_;
        int64_t rem = coreTokens_;
        int64_t curX = xBaseOff;
        int64_t curR = rBaseOff;
        int64_t firstToks = (rem < chunkTokens_) ? rem : chunkTokens_;
        CopyInStep(curX, curR, firstToks);

        while (rem > 0) {
            int64_t curToks = (rem < chunkTokens_) ? rem : chunkTokens_;
            int64_t nxtRem = rem - curToks;
            if (nxtRem > 0) {
                int64_t nxtToks = (nxtRem < chunkTokens_) ? nxtRem : chunkTokens_;
                CopyInStep(curX + stepX, curR + stepR, nxtToks);
            }
            ComputeStep16(curToks, xFp32, yFp32);
            CopyOutStep(curX, curToks);
            curX += stepX;
            curR += stepR;
            rem = nxtRem;
        }
    } else {
        LocalTensor<int32_t> idsUb = idsBuf_.Get<int32_t>();
        SetGatherSrcOffset(idsUb, count_);
        LocalTensor<uint32_t> idsUbUint32 = idsBuf_.Get<uint32_t>();

        int64_t stepX = chunkTokens_ * ysCount_;
        int64_t stepR = chunkTokens_ * rElemsPerTok_;
        int64_t rem = coreTokens_;
        int64_t curX = xBaseOff;
        int64_t curR = rBaseOff;
        int64_t firstToks = (rem < chunkTokens_) ? rem : chunkTokens_;
        CopyInStep(curX, curR, firstToks);

        while (rem > 0) {
            int64_t curToks = (rem < chunkTokens_) ? rem : chunkTokens_;
            int64_t nxtRem = rem - curToks;
            if (nxtRem > 0) {
                int64_t nxtToks = (nxtRem < chunkTokens_) ? nxtRem : chunkTokens_;
                CopyInStep(curX + stepX, curR + stepR, nxtToks);
            }
            ComputeStep32(curToks, idsUbUint32);
            CopyOutStep(curX, curToks);
            curX += stepX;
            curR += stepR;
            rem = nxtRem;
        }
    }
}

} // namespace InplacePartialRotaryMul
#endif
