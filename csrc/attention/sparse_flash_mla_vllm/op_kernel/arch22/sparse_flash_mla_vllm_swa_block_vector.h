/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sparse_flash_mla_vllm_swa_block_vector.h
 * \brief
 */
#ifndef SPARSE_FLASH_MLA_VLLM_SWA_BLOCK_VECTOR_H
#define SPARSE_FLASH_MLA_VLLM_SWA_BLOCK_VECTOR_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "sparse_flash_mla_vllm_common_arch22.h"

namespace SMLAKernel {
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

template <typename SMLAT>
class SWAVectorBlock {
public:
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using KV_T = typename SMLAT::kvType;
    using OUT_T = typename SMLAT::outputType;
    using UPDATE_T = T;
    using SINKS_T = T;
    using MM1_OUT_T = float;
    using MM2_OUT_T = float;

    __aicore__ inline SWAVectorBlock(){};
    __aicore__ inline void ProcessVec0L(const RunInfo &runInfo);
    __aicore__ inline void ProcessVec1L(const RunInfo &info);
    __aicore__ inline void ProcessVec2L(const RunInfo &info);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct ConstInfo &constInfo,
                                      const SparseFlashMlaVllmTilingData *__restrict tilingData);
    __aicore__ inline void InitVec0GlobalTensor(GlobalTensor<KV_T> kvMergeGm, GlobalTensor<KV_T> oriKvGm,
                                                GlobalTensor<int32_t> oriBlockTableGm,
                                                GlobalTensor<int32_t> oriSparseIndicesGm);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm,
                                                GlobalTensor<int32_t> actualSeqLengthsQGm,
                                                GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<T> sinksGm,
                                                GlobalTensor<T> softmaxLseGm, GlobalTensor<int32_t> oriSparseIndicesGm,
                                                GlobalTensor<int32_t> oriTopkLengthGm);
    __aicore__ inline void InitVec2GlobalTensor(GlobalTensor<T> accumOutGm, GlobalTensor<UPDATE_T> vec2ResGm,
                                                GlobalTensor<MM2_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void CopySinksIn();
    __aicore__ inline void SliceAndContactSinksValue(uint32_t nIdx, uint32_t dealRowCount);
    __aicore__ inline void InitSoftmaxDefaultBuffer();
    // ================================Base Vector==========================================
    __aicore__ inline void RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    // ================================Vector1==========================================
    __aicore__ inline void ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount, uint32_t loopId);
    __aicore__ inline void SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                 LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
                                                 uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                 uint32_t actualColumnCount);
    __aicore__ inline void ElewiseCompute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                          const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t startRow,
                                          uint32_t columnCount);
    __aicore__ inline void ProcessLse(const RunInfo &info, const MSplitInfo &mSplitInfo);
    // ================================Vecotr2==========================================
    __aicore__ inline void ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t mStartRow,
                                            uint32_t mDealSize);
    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb, uint32_t wsMStart,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                          uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                              uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                             uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline uint64_t CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx);
    __aicore__ inline void SetInfInBlk(const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t columnCount,
                                       int64_t startId, int64_t endId);

    // BLOCK和REPEAT的字节数
    static constexpr uint64_t BYTE_BLOCK = 32UL;
    static constexpr uint32_t REPEAT_BLOCK_BYTE = 256U;
    // BLOCK和REPEAT的FP32元素数
    static constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(float);
    static constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);
    // repeat stride不能超过256
    static constexpr uint32_t REPEATE_STRIDE_UP_BOUND = 256;
    static constexpr uint64_t MERGE_CACHE_GM_BUF_NUM = 3;
    static constexpr uint64_t MERGE_WORKSPACE_ROW_NUM = 512;

private:
    __aicore__ inline int64_t GetOriSparseKeyGmOffset(int32_t logicalIdx, const RunInfo &runInfo);
    __aicore__ inline void CopyInSingleOriSparseRow(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                    int32_t logicalIdx, const RunInfo &runInfo);
    __aicore__ inline void CopyInOriSparseKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                             int32_t logicalIdx0, int32_t logicalIdx1, const RunInfo &runInfo);
    __aicore__ inline void CopyOutOriSparseMerge(int64_t mte2Size, int64_t mte3Size, int64_t s2GmStartOffset,
                                                 int64_t mergeMte3Idx, const RunInfo &runInfo);
    __aicore__ inline int32_t AlignOriSparseIndexLoadCount(int32_t loadCount);
    __aicore__ inline void LoadOriSparseIndicesGmToUb(uint64_t qTokenOffset, uint32_t n2Idx, uint32_t gmColStart,
                                                      int32_t loadCount, const LocalTensor<int32_t> &dstUb);
    static constexpr bool PAGE_ATTENTION = SMLAT::pageAttention;
    static constexpr bool FLASH_DECODE = SMLAT::flashDecode;
    static constexpr SMLA_LAYOUT LAYOUT_T = SMLAT::layout;
    static constexpr SMLA_LAYOUT KV_LAYOUT_T = SMLAT::kvLayout;

    static constexpr uint64_t SYNC_INPUT_BUF1_FLAG = 2;
    static constexpr uint64_t SYNC_INPUT_BUF1_PONG_FLAG = 3;
    static constexpr uint64_t SYNC_INPUT_BUF2_FLAG = 4;
    static constexpr uint64_t SYNC_INPUT_BUF2_PONG_FLAG = 5;
    static constexpr uint64_t SYNC_OUTPUT_BUF1_FLAG = 4;
    static constexpr uint64_t SYNC_OUTPUT_BUF2_FLAG = 5;
    static constexpr uint64_t SYNC_VEC2_GM_FLAG = 6;
    static constexpr uint64_t SYNC_SINKS_BUF_FLAG = 6;
    static constexpr uint64_t SYNC_INPUT_V0BUF_FLAG = 7;
    static constexpr uint32_t V0_CACHED_BT_OFFSET = 512U;
    static constexpr uint32_t V0_CACHED_BT_MAX_BLOCKS = 1536U;
    static constexpr uint32_t INPUT1_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_32K;
    static constexpr uint32_t SOFTMAX_TMP_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_1K;
    static constexpr uint32_t BASE_BLOCK_MAX_ELEMENT_NUM = ConstInfo::BUFFER_SIZE_BYTE_32K / sizeof(T); // 32768/4=8096
    static constexpr uint32_t BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(T);                               // 32/4=8
    static constexpr uint32_t MAX_N1_SIZE = 128U;
    static constexpr T SOFTMAX_MIN_NUM = -2e38;
    static constexpr SINKS_T R0 = 1.0f;

    const SparseFlashMlaVllmTilingData *__restrict tilingData;

    uint32_t pingpongFlag = 0U;
    ConstInfo constInfo = {};

    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<T> softmaxMaxGm;
    GlobalTensor<T> softmaxSumGm;
    GlobalTensor<T> sinksGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<int32_t> oriSparseIndicesGm;
    GlobalTensor<int32_t> oriTopkLengthGm;
    GlobalTensor<UPDATE_T> vec2ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<T> accumOutGm;
    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<int32_t> blkTableGm_;
    GlobalTensor<KV_T> keyGm_;
    GlobalTensor<int32_t> kvValidSizeGm_;
    GlobalTensor<KV_T> oriKvGm_;
    GlobalTensor<KV_T> cmpKvGm_;
    GlobalTensor<int32_t> oriBlockTableGm_;
    GlobalTensor<int32_t> cmpBlockTableGm_;
    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<T> softmaxLseGm;

    // ================================Local Buffer区====================================
    TBuf<> inputBuff1;  // 32K
    TBuf<> inputBuff2;  // 8K
    TBuf<> outputBuff1; // 32K
    TBuf<> outputBuff2; // 4K

    TBuf<> tmpBuff1;        // 32K
    TBuf<> v0ValidSizeBuff; // 8K
    TBuf<> sinksBuff;       // 1K
    TBuf<> sinksBrcbBuff;   // 12K

    TBuf<> softmaxMaxBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxExpBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxSumBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxMaxDefaultBuff; // 2K
    TBuf<> softmaxSumDefaultBuff; // 2K

    LocalTensor<T> softmaxMaxDefaultUb;
    LocalTensor<T> softmaxSumDefaultUb;

    LocalTensor<T> softmaxMaxUb;
    LocalTensor<T> softmaxSumUb;
    LocalTensor<T> softmaxExpUb;
    LocalTensor<SINKS_T> sinksUb;
    LocalTensor<SINKS_T> sinksBrcbUb;
    LocalTensor<KV_T> kvMergUb_;
    LocalTensor<int32_t> v0TokCacheUb_;
    LocalTensor<int32_t> v0CachedBtUb_;
    int32_t v0CachedBtBIdx_ = -1;
    int32_t v0CachedOriLen_ = 0;
    int32_t elewiseLenBIdx_ = -1;
    int32_t elewiseLenVal_ = 0;
    uint64_t cachedOriSpQTok_ = 0xFFFFFFFFFFFFFFFFULL;
    uint32_t cachedOriSpN2_ = 0xFFFFFFFFU;
    uint32_t cachedOriSpColStart_ = 0xFFFFFFFFU;
    uint32_t cachedOriSpColEnd_ = 0U;
    int32_t cachedOriSpRowLen_ = 0;
    bool cachedOriSpAllValid_ = false;
    bool v0CanVecOri_ = false;
    bool v0CanCacheBt_ = false;
    int32_t oriShiftRightNum_ = 0;
    uint32_t mergeMte3Idx = 0;
    uint32_t cachedSinkHeadIdx_ = 0xFFFFFFFFU;
    uint32_t cachedSinkDealM_ = 0U;
};

// ============================== init ==============================================
template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::InitBuffers(TPipe *pipe)
{
    pipe->InitBuffer(inputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K * 2); // 2:pingpong
    pipe->InitBuffer(inputBuff2, ConstInfo::BUFFER_SIZE_BYTE_8K * 2);  // 2:pingpong
    pipe->InitBuffer(outputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(outputBuff2, ConstInfo::BUFFER_SIZE_BYTE_4K);

    pipe->InitBuffer(tmpBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(v0ValidSizeBuff, ConstInfo::BUFFER_SIZE_BYTE_8K);
    // M_MAX = 512/2vector = 256, 256 * sizeof(T) * N_Buffer
    pipe->InitBuffer(softmaxMaxBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxExpBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);
    pipe->InitBuffer(softmaxSumDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);

    pipe->InitBuffer(sinksBuff, MAX_N1_SIZE * sizeof(SINKS_T));
    // 分配256+N1大小内存，其中256是m轴VEC最大切块
    pipe->InitBuffer(sinksBrcbBuff, MAX_N1_SIZE * sizeof(SINKS_T) * BLOCK_ELEMENT_NUM * 3U);

    softmaxMaxUb = softmaxMaxBuff.Get<T>();
    softmaxSumUb = softmaxSumBuff.Get<T>();
    softmaxExpUb = softmaxExpBuff.Get<T>();

    softmaxMaxDefaultUb = softmaxMaxDefaultBuff.Get<T>();
    softmaxSumDefaultUb = softmaxSumDefaultBuff.Get<T>();

    sinksUb = sinksBuff.Get<SINKS_T>();
    sinksBrcbUb = sinksBrcbBuff.Get<SINKS_T>();
    kvMergUb_ = inputBuff1.Get<KV_T>();
    v0TokCacheUb_ = v0ValidSizeBuff.Get<int32_t>();
    v0CachedBtUb_ = v0TokCacheUb_[V0_CACHED_BT_OFFSET];
    if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
        uint64_t bs = constInfo.paOriBlockSize;
        bool isPow2 = (bs > 0ULL) && ((bs & (bs - 1ULL)) == 0ULL);
        oriShiftRightNum_ = 0;
        if (isPow2) {
            for (uint64_t tmp = bs; tmp > 1ULL; tmp >>= 1ULL) {
                ++oriShiftRightNum_;
            }
        }
        v0CanVecOri_ = isPow2 && (constInfo.sparseBlockSize == 1) && (constInfo.kvHeadNum == 1ULL) &&
                       (constInfo.oriMaxBlockNumPerBatch > 0U) &&
                       (constInfo.oriMaxBlockNumPerBatch <= V0_CACHED_BT_MAX_BLOCKS) &&
                       (constInfo.oriKvStride0 == bs * constInfo.headDim);
        v0CanCacheBt_ = v0CanVecOri_;
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::InitParams(const struct ConstInfo &constInfo,
                                                         const SparseFlashMlaVllmTilingData *__restrict tilingData)
{
    this->constInfo = constInfo;
    this->tilingData = tilingData;
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::InitVec0GlobalTensor(GlobalTensor<KV_T> kvMergeGm,
                                                                   GlobalTensor<KV_T> oriKvGm,
                                                                   GlobalTensor<int32_t> oriBlockTableGm,
                                                                   GlobalTensor<int32_t> oriSparseIndicesGm)
{
    this->kvMergeGm_ = kvMergeGm;
    this->oriKvGm_ = oriKvGm;
    this->oriBlockTableGm_ = oriBlockTableGm;
    this->oriSparseIndicesGm = oriSparseIndicesGm;
}

template <typename SMLAT>
__aicore__ inline int64_t SWAVectorBlock<SMLAT>::GetOriSparseKeyGmOffset(int32_t logicalIdx, const RunInfo &runInfo)
{
    if (logicalIdx < 0 || logicalIdx >= v0CachedOriLen_) {
        return -1;
    }
    uint64_t blockTableIdx;
    uint64_t inBlockIdx;
    if (constInfo.paOriBlockSize == 128ULL) {
        blockTableIdx = static_cast<uint64_t>(logicalIdx) >> 7;
        inBlockIdx = static_cast<uint64_t>(logicalIdx) & 127ULL;
    } else if (constInfo.paOriBlockSize == 64ULL) {
        blockTableIdx = static_cast<uint64_t>(logicalIdx) >> 6;
        inBlockIdx = static_cast<uint64_t>(logicalIdx) & 63ULL;
    } else {
        blockTableIdx = static_cast<uint64_t>(logicalIdx) / constInfo.paOriBlockSize;
        inBlockIdx = static_cast<uint64_t>(logicalIdx) % constInfo.paOriBlockSize;
    }
    uint64_t idInBlockTable = (v0CanCacheBt_ && static_cast<int32_t>(runInfo.bIdx) == v0CachedBtBIdx_) ?
        static_cast<uint64_t>(v0CachedBtUb_.GetValue(static_cast<uint32_t>(blockTableIdx))) :
        static_cast<uint64_t>(oriBlockTableGm_.GetValue(runInfo.bIdx * constInfo.oriMaxBlockNumPerBatch + blockTableIdx));
    return static_cast<int64_t>(idInBlockTable * constInfo.oriKvStride0 +
                                static_cast<uint64_t>(runInfo.n2IdxReal) * constInfo.headDim *
                                    constInfo.paOriBlockSize +
                                inBlockIdx * constInfo.headDim);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::CopyInSingleOriSparseRow(int64_t &mte2Size, int64_t mte3Size,
                                                                       int64_t mergeMte3Idx, int32_t logicalIdx,
                                                                       const RunInfo &runInfo)
{
    int64_t keyOffset = GetOriSparseKeyGmOffset(logicalIdx, runInfo);
    if (keyOffset >= 0) {
        int64_t ubRowOffset =
            mergeMte3Idx % 2 * INPUT1_BUFFER_OFFSET / sizeof(KV_T) + (mte2Size - mte3Size) * constInfo.headDim;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = constInfo.headDim * sizeof(KV_T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPadExtParams<KV_T> padInParams{false, 0, 0, 0};
        DataCopyPad(kvMergUb_[ubRowOffset], oriKvGm_[keyOffset], copyInParams, padInParams);
    }
    mte2Size += constInfo.sparseBlockSize;
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::CopyInOriSparseKv(int64_t &mte2Size, int64_t mte3Size,
                                                                int64_t mergeMte3Idx, int32_t logicalIdx0,
                                                                int32_t logicalIdx1, const RunInfo &runInfo)
{
    int64_t keyOffset1 = GetOriSparseKeyGmOffset(logicalIdx0, runInfo);
    int64_t keyOffset2 = GetOriSparseKeyGmOffset(logicalIdx1, runInfo);
    if (logicalIdx1 < 0) {
        CopyInSingleOriSparseRow(mte2Size, mte3Size, mergeMte3Idx, logicalIdx0, runInfo);
        return;
    }
    if (unlikely(keyOffset1 < 0 && keyOffset2 < 0)) {
        // invalid 行仅占 merge 行位，不搬 KV；V1 按索引刷 -inf，值无关
        mte2Size += 2 * constInfo.sparseBlockSize;
        return;
    }

    int64_t keySrcStride = ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) : (keyOffset2 - keyOffset1)) -
                            constInfo.sparseBlockSize * constInfo.headDim) *
                           static_cast<int64_t>(sizeof(KV_T));
    if (unlikely(keySrcStride >= INT32_MAX || keySrcStride < 0 || keyOffset1 < 0 || keyOffset2 < 0)) {
        CopyInSingleOriSparseRow(mte2Size, mte3Size, mergeMte3Idx, logicalIdx0, runInfo);
        CopyInSingleOriSparseRow(mte2Size, mte3Size, mergeMte3Idx, logicalIdx1, runInfo);
    } else {
        DataCopyExtParams intriParams;
        intriParams.blockLen = constInfo.sparseBlockSize * constInfo.headDim * sizeof(KV_T);
        intriParams.blockCount = (keyOffset1 >= 0) + (keyOffset2 >= 0);
        intriParams.dstStride = 0;
        intriParams.srcStride = keySrcStride;
        DataCopyPadExtParams<KV_T> padParams{false, 0, 0, 0};
        int64_t startGmOffset = keyOffset1 > -1 ? keyOffset1 : keyOffset2;
        if (keyOffset2 > -1 && keyOffset2 < keyOffset1) {
            startGmOffset = keyOffset2;
        }
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * INPUT1_BUFFER_OFFSET / sizeof(KV_T) +
                              (mte2Size - mte3Size) * constInfo.headDim],
                    oriKvGm_[startGmOffset], intriParams, padParams);
        mte2Size += 2 * constInfo.sparseBlockSize;
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::CopyOutOriSparseMerge(int64_t mte2Size, int64_t mte3Size,
                                                                    int64_t s2GmStartOffset, int64_t mergeMte3Idx,
                                                                    const RunInfo &runInfo)
{
    if (mte2Size <= mte3Size) {
        return;
    }
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(mergeMte3Idx % 2 + SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(mergeMte3Idx % 2 + SYNC_INPUT_BUF2_FLAG);

    DataCopy(kvMergeGm_[runInfo.cmpLoop % MERGE_CACHE_GM_BUF_NUM * MERGE_WORKSPACE_ROW_NUM * constInfo.headDim +
                        (s2GmStartOffset + mte3Size) * constInfo.headDim],
             kvMergUb_[mergeMte3Idx % 2 * INPUT1_BUFFER_OFFSET / sizeof(KV_T)],
             static_cast<uint32_t>((mte2Size - mte3Size) * constInfo.headDim));
}

template <typename SMLAT>
__aicore__ inline int32_t SWAVectorBlock<SMLAT>::AlignOriSparseIndexLoadCount(int32_t loadCount)
{
    if (loadCount <= 0) {
        return 0;
    }
    // MTE blockLen must be 32B-aligned; int32 slot count aligns to 8 elements.
    return ((loadCount + 7) / 8) * 8;
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::LoadOriSparseIndicesGmToUb(uint64_t qTokenOffset, uint32_t n2Idx,
                                                                         uint32_t gmColStart, int32_t loadCount,
                                                                         const LocalTensor<int32_t> &dstUb)
{
    if (loadCount <= 0 || constInfo.oriSparseIndexWidth == 0) {
        return;
    }
    int32_t remain = static_cast<int32_t>(constInfo.oriSparseIndexWidth) - static_cast<int32_t>(gmColStart);
    int32_t validCount = (remain < loadCount) ? remain : loadCount;
    if (validCount <= 0) {
        return;
    }
    int32_t alignedCount = AlignOriSparseIndexLoadCount(loadCount);
    uint64_t gmOffset = (qTokenOffset * constInfo.kvHeadNum + n2Idx) * constInfo.oriSparseIndexWidth + gmColStart;
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(validCount) * sizeof(int32_t);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams;
    padParams.isPad = true;
    padParams.leftPadding = 0;
    padParams.rightPadding = static_cast<uint8_t>(alignedCount - validCount);
    padParams.paddingValue = -1;
    DataCopyPad(dstUb, oriSparseIndicesGm[gmOffset], copyParams, padParams);
    event_t mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(mte2ToS);
    WaitFlag<HardEvent::MTE2_S>(mte2ToS);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ProcessVec0L(const RunInfo &runInfo)
{
    int64_t s2ProcessSize = runInfo.v0S2DealSize;
    if (s2ProcessSize <= 0) {
        return;
    }
    uint32_t sparseColStart = runInfo.s2Idx * constInfo.s2BaseSize + static_cast<uint32_t>(runInfo.v0S2Start);
    int64_t s2Pair = CeilDiv(s2ProcessSize, 2 * constInfo.sparseBlockSize);
    int64_t s2SplitPoint = SMLAAlign(s2Pair, 2) * constInfo.sparseBlockSize;
    int64_t s2GmStartOffset = GetSubBlockIdx() == 0 ? 0 : s2SplitPoint;
    int64_t s2GmLimit = GetSubBlockIdx() == 0 ? s2SplitPoint : s2ProcessSize;
    if (s2GmLimit > s2ProcessSize) {
        s2GmLimit = s2ProcessSize;
    }
    if (s2GmStartOffset >= s2GmLimit) {
        return;
    }

    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);

    int64_t s2LocalSize = s2GmLimit - s2GmStartOffset;
    if (static_cast<int32_t>(runInfo.bIdx) != v0CachedBtBIdx_) {
        v0CachedOriLen_ = actualSeqLengthsKVGm.GetValue(runInfo.bIdx);
        if (v0CanCacheBt_) {
            DataCopyExtParams btParams;
            btParams.blockCount = 1;
            btParams.blockLen = static_cast<uint32_t>(constInfo.oriMaxBlockNumPerBatch * sizeof(int32_t));
            btParams.srcStride = 0;
            btParams.dstStride = 0;
            DataCopyPadExtParams<int32_t> btPad{false, 0, 0, 0};
            DataCopyPad(v0CachedBtUb_, oriBlockTableGm_[runInfo.bIdx * constInfo.oriMaxBlockNumPerBatch], btParams,
                        btPad);
        }
        v0CachedBtBIdx_ = static_cast<int32_t>(runInfo.bIdx);
    }

    bool vecReady = false;
    if (v0CanVecOri_ && s2LocalSize <= 256 &&
        sparseColStart + static_cast<uint32_t>(s2GmLimit) <= constInfo.oriSparseIndexWidth) {
        uint32_t cntAlign = static_cast<uint32_t>((s2LocalSize + 7) & ~7);
        LocalTensor<int32_t> sparseIdxUb = tmpBuff1.Get<int32_t>();
        uint64_t gmOffset = (runInfo.qTokenOffset * constInfo.kvHeadNum + runInfo.n2IdxReal) *
                                constInfo.oriSparseIndexWidth +
                            sparseColStart + static_cast<uint32_t>(s2GmStartOffset);
        DataCopyExtParams idxParams;
        idxParams.blockCount = 1;
        idxParams.blockLen = static_cast<uint32_t>(s2LocalSize * sizeof(int32_t));
        idxParams.srcStride = 0;
        idxParams.dstStride = 0;
        DataCopyPadExtParams<int32_t> idxPad{false, 0, 0, 0};
        DataCopyPad(sparseIdxUb, oriSparseIndicesGm[gmOffset], idxParams, idxPad);
        SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_V0BUF_FLAG);
        WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_V0BUF_FLAG);

        if (unlikely(cntAlign > static_cast<uint32_t>(s2LocalSize))) {
            SetFlag<AscendC::HardEvent::MTE2_S>(SYNC_INPUT_V0BUF_FLAG);
            WaitFlag<AscendC::HardEvent::MTE2_S>(SYNC_INPUT_V0BUF_FLAG);
            int32_t validPad = sparseIdxUb.GetValue(0);
            for (uint32_t p = static_cast<uint32_t>(s2LocalSize); p < cntAlign; ++p) {
                sparseIdxUb.SetValue(p, validPad);
            }
            SetFlag<AscendC::HardEvent::S_V>(SYNC_INPUT_V0BUF_FLAG);
            WaitFlag<AscendC::HardEvent::S_V>(SYNC_INPUT_V0BUF_FLAG);
        }

        LocalTensor<int32_t> pageIdxUb = sparseIdxUb[256];
        LocalTensor<int32_t> offsetUb = pageIdxUb[256];
        LocalTensor<float> sparseFpUb = offsetUb[256].template ReinterpretCast<float>();
        LocalTensor<float> reduceWork0 = sparseFpUb[256];
        LocalTensor<float> reduceWork1 = reduceWork0[256];
        LocalTensor<float> boundsUb = reduceWork1[256];

        Cast(sparseFpUb, sparseIdxUb, RoundMode::CAST_NONE, cntAlign);
        ShiftRight(pageIdxUb, sparseIdxUb, oriShiftRightNum_, cntAlign);
        PipeBarrier<PIPE_V>();
        ReduceMin(boundsUb, sparseFpUb, reduceWork0, cntAlign, false);
        ReduceMax(boundsUb[8], sparseFpUb, reduceWork1, cntAlign, false);
        SetFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
        ShiftLeft(offsetUb, pageIdxUb, oriShiftRightNum_, cntAlign);
        PipeBarrier<PIPE_V>();
        Sub(offsetUb, sparseIdxUb, offsetUb, cntAlign);
        ShiftLeft(pageIdxUb, pageIdxUb, static_cast<int32_t>(2), cntAlign);
        WaitFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);

        if (likely(boundsUb.GetValue(0) >= 0.0f && boundsUb.GetValue(8) < static_cast<float>(v0CachedOriLen_))) {
            PipeBarrier<PIPE_V>();
            Gather(v0TokCacheUb_, v0CachedBtUb_, pageIdxUb.template ReinterpretCast<uint32_t>(), 0, cntAlign);
            PipeBarrier<PIPE_V>();
            ShiftLeft(v0TokCacheUb_, v0TokCacheUb_, oriShiftRightNum_, cntAlign);
            PipeBarrier<PIPE_V>();
            Add(v0TokCacheUb_, v0TokCacheUb_, offsetUb, cntAlign);
            SetFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
            WaitFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
            vecReady = true;
        }
    }

    if (vecReady && constInfo.headDim == 512U && sizeof(KV_T) == 2U) {
        const int64_t cmpGmBase =
            static_cast<int64_t>(runInfo.cmpLoop % MERGE_CACHE_GM_BUF_NUM) * MERGE_WORKSPACE_ROW_NUM * 512 +
            (s2GmStartOffset << 9);
        DataCopyPadExtParams<KV_T> padParams{false, 0, 0, 0};
        DataCopyExtParams pairParams;
        pairParams.blockCount = 2;
        pairParams.blockLen = 512U * sizeof(KV_T);
        pairParams.dstStride = 0;

        for (int64_t chunkStart = 0; chunkStart < s2LocalSize; chunkStart += 32) {
            uint32_t slot = mergeMte3Idx & 1U;
            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot + SYNC_INPUT_BUF2_FLAG);
            LocalTensor<KV_T> dstUb = kvMergUb_[slot * (INPUT1_BUFFER_OFFSET / sizeof(KV_T))];
            int64_t chunkEnd = (chunkStart + 32 < s2LocalSize) ? (chunkStart + 32) : s2LocalSize;
            int64_t pairEnd = chunkStart + ((chunkEnd - chunkStart) & ~1LL);
            int64_t ubOff = 0;
            for (int64_t i = chunkStart; i < pairEnd; i += 2) {
                int32_t t0 = v0TokCacheUb_.GetValue(i);
                int32_t t1 = v0TokCacheUb_.GetValue(i + 1);
                int32_t lo = (t0 < t1) ? t0 : t1;
                int32_t hi = (t0 < t1) ? t1 : t0;
                uint32_t gap = static_cast<uint32_t>(hi - lo - 1);
                if (likely(gap < 0x200000U)) {
                    pairParams.srcStride = gap << 10;
                    DataCopyPad(dstUb[ubOff], oriKvGm_[static_cast<int64_t>(lo) << 9], pairParams, padParams);
                } else {
                    DataCopy(dstUb[ubOff], oriKvGm_[static_cast<int64_t>(t0) << 9], 512U);
                    DataCopy(dstUb[ubOff + 512], oriKvGm_[static_cast<int64_t>(t1) << 9], 512U);
                }
                ubOff += 1024;
            }
            if (unlikely(pairEnd < chunkEnd)) {
                int32_t t0 = v0TokCacheUb_.GetValue(pairEnd);
                DataCopy(dstUb[ubOff], oriKvGm_[static_cast<int64_t>(t0) << 9], 512U);
            }
            SetFlag<AscendC::HardEvent::MTE2_MTE3>(slot + SYNC_INPUT_BUF2_FLAG);
            WaitFlag<AscendC::HardEvent::MTE2_MTE3>(slot + SYNC_INPUT_BUF2_FLAG);
            DataCopy(kvMergeGm_[cmpGmBase + (chunkStart << 9)], dstUb,
                     static_cast<uint32_t>((chunkEnd - chunkStart) << 9));
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot + SYNC_INPUT_BUF2_FLAG);
            mergeMte3Idx++;
        }
    } else {
        int64_t mte2Size = 0;
        int64_t mte3Size = 0;
        bool needWaitMte3ToMte2 = true;
        LocalTensor<int32_t> sliceUb = v0ValidSizeBuff.Get<int32_t>();
        LoadOriSparseIndicesGmToUb(runInfo.qTokenOffset, runInfo.n2IdxReal,
                                   sparseColStart + static_cast<uint32_t>(s2GmStartOffset),
                                   static_cast<int32_t>(s2LocalSize), sliceUb);
        for (int64_t s2GmOffsetArray = 0; s2GmOffsetArray < s2LocalSize;
             s2GmOffsetArray += 2 * constInfo.sparseBlockSize) {
            if (needWaitMte3ToMte2) {
                WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2 + SYNC_INPUT_BUF2_FLAG);
                needWaitMte3ToMte2 = false;
            }
            int32_t logicalIdx0 = sliceUb.GetValue(static_cast<uint32_t>(s2GmOffsetArray));
            int32_t logicalIdx1 = -1;
            if (s2GmOffsetArray + constInfo.sparseBlockSize < s2LocalSize) {
                logicalIdx1 = sliceUb.GetValue(static_cast<uint32_t>(s2GmOffsetArray + constInfo.sparseBlockSize));
            }
            CopyInOriSparseKv(mte2Size, mte3Size, mergeMte3Idx, logicalIdx0, logicalIdx1, runInfo);
            if ((mte2Size - mte3Size + 2 * constInfo.sparseBlockSize > 32) ||
                s2GmOffsetArray + 2 * constInfo.sparseBlockSize >= s2LocalSize) {
                CopyOutOriSparseMerge(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                mte3Size = mte2Size;
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2 + SYNC_INPUT_BUF2_FLAG);
                mergeMte3Idx++;
                needWaitMte3ToMte2 = true;
            }
        }
    }

    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::InitVec1GlobalTensor(
    GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm, GlobalTensor<int32_t> actualSeqLengthsQGm,
    GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<SINKS_T> sinksGm, GlobalTensor<T> softmaxLseGm,
    GlobalTensor<int32_t> oriSparseIndicesGm, GlobalTensor<int32_t> oriTopkLengthGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->actualSeqLengthsQGm = actualSeqLengthsQGm;
    this->actualSeqLengthsKVGm = actualSeqLengthsKVGm;
    this->sinksGm = sinksGm;
    this->softmaxLseGm = softmaxLseGm;
    this->oriSparseIndicesGm = oriSparseIndicesGm;
    this->oriTopkLengthGm = oriTopkLengthGm;
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::InitVec2GlobalTensor(GlobalTensor<T> accumOutGm,
                                                                   GlobalTensor<UPDATE_T> vec2ResGm,
                                                                   GlobalTensor<MM2_OUT_T> mm2ResGm,
                                                                   GlobalTensor<OUT_T> attentionOutGm)
{
    this->accumOutGm = accumOutGm;
    this->vec2ResGm = vec2ResGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::AllocEventID()
{
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    if (constInfo.hasOriSparseIndices) {
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::FreeEventID()
{
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    if (constInfo.hasOriSparseIndices) {
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    }
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::CopySinksIn()
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1U;
    dataCopyParams.blockLen = constInfo.qHeadNum * sizeof(T);
    dataCopyParams.srcStride = 0U;
    dataCopyParams.dstStride = 0U;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(sinksUb, sinksGm, dataCopyParams, padParams);
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_SINKS_BUF_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_SINKS_BUF_FLAG);
    uint32_t repeatTimes = (constInfo.qHeadNum + BLOCK_ELEMENT_NUM - 1U) / BLOCK_ELEMENT_NUM; // 每次处理 8 datablocks
    Brcb(sinksBrcbUb, sinksUb, repeatTimes, {1, BLOCK_ELEMENT_NUM});
    PipeBarrier<PIPE_V>();

    DataCopyParams repeatParams;
    repeatParams.blockCount = 1; // 搬到有一个块超过单个vec核减分核M轴大小即可，核间切分每个vec256
    repeatParams.blockLen = constInfo.qHeadNum;
    repeatParams.srcStride = 0U;
    repeatParams.dstStride = 0U;
    for (uint32_t i = 1U; i <= 256U / constInfo.qHeadNum; i++) {
        DataCopy(sinksBrcbUb[constInfo.qHeadNum * BLOCK_ELEMENT_NUM * i], sinksBrcbUb, repeatParams);
    }
    PipeBarrier<PIPE_V>();
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::SliceAndContactSinksValue(uint32_t nIdx, uint32_t dealRowCount)
{
    // 由于WholeReduceMax接口中repeatTimes支持范围（0,255），因此需要分多次调用WholeReduceMax，这里就使用每次repeatTime=128
    uint32_t repeatTimesOnce = 128;
    uint32_t loopTimes = (dealRowCount + repeatTimesOnce - 1) / repeatTimesOnce;
    uint32_t repeatTimes = repeatTimesOnce;

    for (uint32_t loop = 0; loop < loopTimes; ++loop) {
        if (loop == loopTimes - 1) {
            repeatTimes = dealRowCount - loop * repeatTimesOnce;
        }
        WholeReduceMax(softmaxMaxDefaultUb[loop * repeatTimesOnce],
                       sinksBrcbUb[(nIdx + loop * repeatTimesOnce) * BLOCK_ELEMENT_NUM],
                       BLOCK_ELEMENT_NUM * BLOCK_ELEMENT_NUM, repeatTimes, 1, 0, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::InitSoftmaxDefaultBuffer()
{
    CopySinksIn();
    Duplicate(softmaxMaxDefaultUb, SOFTMAX_MIN_NUM, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
    Duplicate(softmaxSumDefaultUb, R0, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ElewiseCompute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                             const LocalTensor<T> &mmResUb, uint32_t startRow,
                                                             uint32_t dealRowCount, uint32_t columnCount)
{
    Muls(mmResUb, mmResUb, static_cast<T>(tilingData->baseParams.softmaxScale), dealRowCount * columnCount);
    uint32_t gs1StartIdx = info.gS1Idx + mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow;
    uint32_t gs1EndIdx = gs1StartIdx + dealRowCount;
    uint32_t s1StartIdx = gs1StartIdx / constInfo.gSize;
    uint32_t s1EndIdx = gs1EndIdx / constInfo.gSize;
    uint32_t gStartIdx = gs1StartIdx % constInfo.gSize;
    uint32_t gEndIdx = gs1EndIdx % constInfo.gSize;
    uint32_t dealTempSize = 0;
    uint32_t ubOffset = 0;
    if (info.isOriOnly) {
        if (constInfo.hasOriSparseIndices) {
            if (static_cast<int32_t>(info.bIdx) != elewiseLenBIdx_) {
                elewiseLenVal_ = actualSeqLengthsKVGm.GetValue(info.bIdx);
                elewiseLenBIdx_ = static_cast<int32_t>(info.bIdx);
            }
            int32_t oriLenLimit = elewiseLenVal_;
            uint32_t validCols = Min(info.actualSingleProcessSInnerSize, columnCount);
            uint32_t sparseColStart = info.s2Idx * constInfo.s2BaseSize;
            uint64_t qSeqBase = 0;
            if constexpr (LAYOUT_T == SMLA_LAYOUT::TND) {
                qSeqBase = static_cast<uint64_t>(actualSeqLengthsQGm.GetValue(info.bIdx));
            } else {
                qSeqBase = static_cast<uint64_t>(info.bIdx) * constInfo.qSeqSize;
            }
            for (uint32_t i = s1StartIdx; i <= s1EndIdx; i++) {
                dealTempSize = constInfo.gSize - gStartIdx;
                if (i == s1EndIdx) {
                    dealTempSize = gEndIdx - gStartIdx;
                }
                if (dealTempSize == 0) {
                    continue;
                }
                uint64_t qTokenOffsetForS1 = qSeqBase + static_cast<uint64_t>(i);
                bool sameTok = (qTokenOffsetForS1 == cachedOriSpQTok_ && info.n2IdxReal == cachedOriSpN2_);
                int32_t rowLen;
                if (likely(sameTok)) {
                    rowLen = cachedOriSpRowLen_;
                } else {
                    uint64_t topkLenOffset = qTokenOffsetForS1 * constInfo.kvHeadNum + info.n2IdxReal;
                    rowLen = oriTopkLengthGm.GetValue(topkLenOffset);
                    cachedOriSpQTok_ = qTokenOffsetForS1;
                    cachedOriSpN2_ = info.n2IdxReal;
                    cachedOriSpRowLen_ = rowLen;
                    cachedOriSpColStart_ = 0xFFFFFFFFU;
                    cachedOriSpAllValid_ = false;
                }
                if (rowLen <= 0) {
                    SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, 0, static_cast<int64_t>(columnCount - 1));
                    ubOffset += dealTempSize * columnCount;
                    gStartIdx = 0;
                    continue;
                }
                uint32_t colEnd = 0;
                uint32_t tailStart = 0;
                if (static_cast<uint32_t>(rowLen) > sparseColStart) {
                    colEnd = Min(validCols, static_cast<uint32_t>(rowLen) - sparseColStart);
                    tailStart = static_cast<uint32_t>(rowLen) - sparseColStart;
                }
                if (colEnd > 0) {
                    bool cachedValid = (sameTok && sparseColStart == cachedOriSpColStart_ &&
                                        colEnd == cachedOriSpColEnd_ && cachedOriSpAllValid_);
                    if (unlikely(!cachedValid)) {
                        LocalTensor<int32_t> rowIndexUb = tmpBuff1.Get<int32_t>();
                        bool needScalarScan = true;
                        if (colEnd <= 512U && (colEnd & 7U) == 0U &&
                            sparseColStart + colEnd <= constInfo.oriSparseIndexWidth) {
                            uint64_t gmOff = (qTokenOffsetForS1 * constInfo.kvHeadNum + info.n2IdxReal) *
                                                 constInfo.oriSparseIndexWidth +
                                             sparseColStart;
                            DataCopyExtParams cp;
                            cp.blockCount = 1;
                            cp.blockLen = static_cast<uint32_t>(colEnd * sizeof(int32_t));
                            cp.srcStride = 0;
                            cp.dstStride = 0;
                            DataCopyPadExtParams<int32_t> pp{false, 0, 0, 0};
                            DataCopyPad(rowIndexUb, oriSparseIndicesGm[gmOff], cp, pp);
                            SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_V0BUF_FLAG);
                            WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_V0BUF_FLAG);
                            LocalTensor<float> fpUb = rowIndexUb[512].template ReinterpretCast<float>();
                            LocalTensor<float> rw0 = fpUb[512];
                            LocalTensor<float> rw1 = rw0[512];
                            LocalTensor<float> bnd = rw1[512];
                            Cast(fpUb, rowIndexUb, RoundMode::CAST_NONE, colEnd);
                            PipeBarrier<PIPE_V>();
                            ReduceMin(bnd, fpUb, rw0, colEnd, false);
                            ReduceMax(bnd[8], fpUb, rw1, colEnd, false);
                            SetFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
                            WaitFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
                            if (likely(bnd.GetValue(0) >= 0.0f && bnd.GetValue(8) < static_cast<float>(oriLenLimit))) {
                                needScalarScan = false;
                                cachedOriSpColStart_ = sparseColStart;
                                cachedOriSpColEnd_ = colEnd;
                                cachedOriSpAllValid_ = true;
                            }
                        } else {
                            LoadOriSparseIndicesGmToUb(qTokenOffsetForS1, info.n2IdxReal, sparseColStart,
                                                       static_cast<int32_t>(colEnd), rowIndexUb);
                        }
                        if (unlikely(needScalarScan)) {
                            for (uint32_t k = 0; k < colEnd; ++k) {
                                int32_t logicalIdx = rowIndexUb.GetValue(k);
                                if (logicalIdx < 0 || logicalIdx >= oriLenLimit) {
                                    SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, static_cast<int64_t>(k),
                                                static_cast<int64_t>(k));
                                }
                            }
                        }
                    }
                }
                if (tailStart < validCols) {
                    SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, static_cast<int64_t>(tailStart),
                                static_cast<int64_t>(validCols - 1));
                }
                if (info.actualSingleProcessSInnerSize < columnCount) {
                    SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount,
                                static_cast<int64_t>(info.actualSingleProcessSInnerSize),
                                static_cast<int64_t>(columnCount - 1));
                }
                ubOffset += dealTempSize * columnCount;
                gStartIdx = 0;
            }
        } else {
            int32_t right = info.oriDealSize + s1StartIdx - info.gS1Idx / constInfo.gSize;
            int32_t left = Max(0, static_cast<int32_t>(right) - constInfo.oriWinLeft + constInfo.oriWinRight);
            for (uint32_t i = s1StartIdx; i <= s1EndIdx; i++) {
                dealTempSize = constInfo.gSize - gStartIdx;
                if (i == s1EndIdx) {
                    dealTempSize = gEndIdx - gStartIdx;
                }
                if (dealTempSize == 0) {
                    continue;
                }
                // SWA bounded replay: in band mode a supplied ori_topk_length is
                // how many ori KV entries this query token may see -- per token,
                // which the window's own scalar width cannot express. Keep that
                // many ending at the same right edge. max() keeps ori_win_left as
                // the upper bound, so this only ever narrows.
                if (constInfo.hasOriTopkLength && constInfo.oriMaskMode == 4U) {
                    uint64_t qTokenOffset = 0;
                    if constexpr (LAYOUT_T == SMLA_LAYOUT::TND) {
                        qTokenOffset = static_cast<uint64_t>(actualSeqLengthsQGm.GetValue(info.bIdx)) + i;
                    } else {
                        qTokenOffset = static_cast<uint64_t>(info.bIdx) * constInfo.qSeqSize + i;
                    }
                    int32_t rowLen = oriTopkLengthGm.GetValue(qTokenOffset * constInfo.kvHeadNum + info.n2IdxReal);
                    if (rowLen > 0) {
                        left = Max(left, right - rowLen + 1);
                    }
                }
                SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, 0, left - 1);
                SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, right + 1, columnCount - 1);
                right = Min(right + 1, columnCount - 1);
                left = Max(0, static_cast<int32_t>(right) - constInfo.oriWinLeft + constInfo.oriWinRight);
                ubOffset += dealTempSize * columnCount;
                gStartIdx = 0;
            }
        }
    } else if (info.isOriCmpMix) {
        int32_t oriRight = info.oriDealSize + s1StartIdx - info.gS1Idx / constInfo.gSize;
        int32_t oriLeft = Max(0, static_cast<int32_t>(oriRight) - constInfo.oriWinLeft + constInfo.oriWinRight);
        int32_t noMaskCmpSize = info.cmpMaskRight + s1StartIdx + 1;
        int32_t actNoMaskCmpSize = 0;
        int32_t cmpRight = 0;
        for (uint32_t i = s1StartIdx; i <= s1EndIdx; i++) {
            dealTempSize = constInfo.gSize - gStartIdx;
            if (i == s1EndIdx) {
                dealTempSize = gEndIdx - gStartIdx;
            }
            if (dealTempSize == 0) {
                continue;
            }
            actNoMaskCmpSize = noMaskCmpSize / constInfo.cmpRatio;
            if (actNoMaskCmpSize <= 0) {
                cmpRight = 0;
            } else {
                cmpRight = Min(actNoMaskCmpSize, constInfo.s2BaseSize - info.actualSingleProcessSInnerOriSize);
            }
            SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, 0, oriLeft - 1);
            SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, oriRight + 1,
                        info.actualSingleProcessSInnerOriSize - 1);
            oriRight = Min(oriRight + 1, info.actualSingleProcessSInnerOriSize);
            oriLeft = Max(0, static_cast<int32_t>(oriRight) - constInfo.oriWinLeft + constInfo.oriWinRight);
            SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, cmpRight + info.actualSingleProcessSInnerOriSize,
                        columnCount - 1);
            noMaskCmpSize += 1;
            ubOffset += dealTempSize * columnCount;
            gStartIdx = 0;
        }
    } else {
        int32_t noMaskCmpSize = info.cmpMaskRight + s1StartIdx + 1;
        int32_t actNoMaskCmpSize = 0;
        int32_t right = 0;
        // relativeS2Idx is the cmp tile index relative to the current batch.
        // s2Idx may include the global task index.
        int64_t cmpTileStart =
            static_cast<int64_t>(info.relativeS2Idx) * constInfo.s2BaseSize + static_cast<int64_t>(info.s2StartPoint);
        for (uint32_t i = s1StartIdx; i <= s1EndIdx; i++) {
            actNoMaskCmpSize = noMaskCmpSize / constInfo.cmpRatio;
            if (actNoMaskCmpSize <= 0) {
                right = 0;
            } else {
                right = actNoMaskCmpSize - cmpTileStart;
            }
            dealTempSize = constInfo.gSize - gStartIdx;
            if (i == s1EndIdx) {
                dealTempSize = gEndIdx - gStartIdx;
            }
            if (dealTempSize == 0) {
                continue;
            }
            SetInfInBlk(mmResUb[ubOffset], dealTempSize, columnCount, right, columnCount - 1);
            noMaskCmpSize += 1;
            ubOffset += dealTempSize * columnCount;
            gStartIdx = 0;
        }
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::SetInfInBlk(const LocalTensor<T> &mmResUb, uint32_t dealRowCount,
                                                          uint32_t columnCount, int64_t startId, int64_t endId)
{
    //       startId     endId
    // x x x   0      0   0     x x x
    // 从startId到endId部分置-inf, endId、startId为endId一个blk内部的下标
    // 左闭右闭
    if (startId > endId) {
        return;
    }
    int64_t start = startId < 0 ? 0 : startId;
    int64_t end = endId >= static_cast<int64_t>(columnCount) ? static_cast<int64_t>(columnCount) - 1 : endId;
    if (start > end) {
        return;
    }

    uint64_t curStart = static_cast<uint64_t>(start);
    uint64_t curEnd = static_cast<uint64_t>(end);
    while (curStart <= curEnd) {
        uint64_t blockStart = curStart / BLOCK_ELEMENT_NUM * BLOCK_ELEMENT_NUM;
        uint64_t blockEnd = blockStart + BLOCK_ELEMENT_NUM - 1;
        blockEnd = blockEnd > curEnd ? curEnd : blockEnd;

        uint64_t preMask = (1llu << (curStart - blockStart)) - 1;
        uint64_t postMask = ~((1llu << (blockEnd - blockStart + 1)) - 1);
        uint64_t mask[1] = {~(preMask | postMask)};
        Duplicate(mmResUb[blockStart], SOFTMAX_MIN_NUM, mask, dealRowCount, 1, columnCount / BLOCK_ELEMENT_NUM);
        curStart = blockEnd + 1;
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                    LocalTensor<T> &mmResUb,
                                                                    LocalTensor<uint8_t> &softmaxTmpUb,
                                                                    uint32_t startRow, uint32_t dealRowCount,
                                                                    uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> inSumTensor;
    LocalTensor<T> inMaxTensor;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    if (info.isFirstSInnerLoop) {
        inMaxTensor = softmaxMaxDefaultUb[startRow];
        inSumTensor = softmaxSumDefaultUb;
    } else {
        uint32_t inIdx = (info.loop - 1) % (constInfo.preLoadNum);
        inMaxTensor = softmaxMaxUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
        inSumTensor = softmaxSumUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
    }
    if (actualColumnCount != 0) {
        SoftMaxShapeInfo srcShape{dealRowCount, columnCount, dealRowCount, actualColumnCount};
        SoftMaxTiling newTiling =
            SoftMaxFlashV2TilingFunc(srcShape, sizeof(T), sizeof(T), softmaxTmpUb.GetSize(), true, false);
        SoftmaxFlashV2<T, true, true, false, false, SMLA_SOFTMAX_FLASHV2_CFG_WITHOUT_BRC>(
            mmResUb, softmaxSumUb[softmaxOutOffset], softmaxMaxUb[softmaxOutOffset], mmResUb,
            softmaxExpUb[softmaxOutOffset], inSumTensor, inMaxTensor, softmaxTmpUb, newTiling, srcShape);
    } else {
        uint32_t dealRowCountAlign = SMLAAlign(dealRowCount, FP32_BLOCK_ELEMENT_NUM);
        DataCopy(softmaxSumUb[softmaxOutOffset], inSumTensor, dealRowCountAlign);
        PipeBarrier<PIPE_V>();
        DataCopy(softmaxMaxUb[softmaxOutOffset], inMaxTensor, dealRowCountAlign);
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ProcessLse(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint64_t lseOffset;
    if (constInfo.outputLayout == SMLA_LAYOUT::TND) {
        uint32_t tBase = actualSeqLengthsQGm.GetValue(info.bIdx);
        lseOffset = (tBase + info.s1Idx) * constInfo.gSize + info.n2IdxReal * constInfo.qSeqSize * constInfo.gSize;
    } else if (constInfo.outputLayout == SMLA_LAYOUT::BSND) {
        lseOffset = info.bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.gSize +
                    info.n2IdxReal * constInfo.qSeqSize * constInfo.gSize + info.s1Idx * constInfo.gSize;
    }
    lseOffset = lseOffset + mSplitInfo.nBufferStartM + mSplitInfo.vecStartM;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    auto sumTensor = softmaxSumUb[softmaxOffset];
    auto maxTensor = softmaxMaxUb[softmaxOffset];
    auto outLSETensor = outputBuff2.Get<T>();
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = mSplitInfo.vecDealM * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    PipeBarrier<PIPE_V>();
    Log(outLSETensor, sumTensor, mSplitInfo.vecDealM);
    PipeBarrier<PIPE_V>();
    Add(outLSETensor, outLSETensor, maxTensor, mSplitInfo.vecDealM);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);

    DataCopyPad(softmaxLseGm[lseOffset], outLSETensor, dataCopyParams);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                   uint32_t startRow, uint32_t dealRowCount,
                                                                   uint32_t columnCount, uint32_t loopId)
{
    uint32_t computeSize = dealRowCount * columnCount;
    uint64_t inOutGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.mmResUbSize +
                             (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow) * columnCount;
    LocalTensor<MM1_OUT_T> mmResUb = inputBuff1.Get<MM1_OUT_T>();
    mmResUb = mmResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM1_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    DataCopy(mmResUb, mm1ResGm[inOutGmOffset], computeSize);
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    ElewiseCompute(info, mSplitInfo, mmResUb, startRow, dealRowCount, columnCount);

    PipeBarrier<PIPE_V>();
    LocalTensor<T> tmpAFloorUb = tmpBuff1.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();

    SoftmaxFlashV2Compute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                          info.actualSingleProcessSInnerSize);
    PipeBarrier<PIPE_V>();
    LocalTensor<KV_T> tmpMMResCastTensor = outputBuff1.Get<KV_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);

    Cast(tmpMMResCastTensor, mmResUb, AscendC::RoundMode::CAST_ROUND, computeSize);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(vec1ResGm[inOutGmOffset], tmpMMResCastTensor, computeSize);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint32_t mSplitSize = info.actualSingleProcessSInnerSize == 0 ?
                              16 :
                              BASE_BLOCK_MAX_ELEMENT_NUM / info.actualSingleProcessSInnerSizeAlign;
    // 1. 向下8对齐是因为UB操作至少32B
    // 2. info.actualSingleProcessSInnerSizeAlign最大512, mSplitSize可以确保最小为16
    mSplitSize = mSplitSize / 8 * 8;

    if (mSplitSize > mSplitInfo.vecDealM) {
        mSplitSize = mSplitInfo.vecDealM;
    }
    uint32_t loopCount = (mSplitInfo.vecDealM + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mSplitInfo.vecDealM - (loopCount - 1) * mSplitSize;

    if (info.isFirstSInnerLoop) {
        uint32_t sinkHeadIdx =
            (info.n2IdxReal * constInfo.gSize + mSplitInfo.nBufferStartM + mSplitInfo.vecStartM) % constInfo.qHeadNum;
        if (unlikely(sinkHeadIdx != cachedSinkHeadIdx_ || mSplitInfo.vecDealM != cachedSinkDealM_)) {
            SliceAndContactSinksValue(sinkHeadIdx, mSplitInfo.vecDealM);
            cachedSinkHeadIdx_ = sinkHeadIdx;
            cachedSinkDealM_ = mSplitInfo.vecDealM;
        }
    }

    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm1ResBaseBlock(info, mSplitInfo, i * mSplitSize, dealSize, info.actualSingleProcessSInnerSizeAlign, i);
        pingpongFlag ^= 1; // pingpong 0 1切换
    }
}

// =======================vec1=============================

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ProcessVec1L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }

        CrossCoreWaitFlag(constInfo.syncC1V1);
        // vec1 compute
        ProcessVec1SingleBuf(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C2);

        // move lse for flash decode or FA
        if (constInfo.returnSoftmaxLse && info.s2Idx == info.curSInnerLoopTimes - 1) {
            ProcessLse(info, mSplitInfo);
        }
    }
}

// =======================vec2=============================

template <typename SMLAT>
__aicore__ inline uint64_t SWAVectorBlock<SMLAT>::CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx)
{
    return 0;
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }

    ProcessVec2Inner(info, mSplitInfo, 0, mSplitInfo.vecDealM);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ProcessVec2L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }
        CrossCoreWaitFlag(constInfo.syncC2V2);
        ProcessVec2SingleBuf(info, mSplitInfo);
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                               uint32_t mStartRow, uint32_t mDealSize)
{
    uint32_t mSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / constInfo.headDim;
    if (mSplitSize > mDealSize) {
        mSplitSize = mDealSize;
    }
    if (!info.isFirstSInnerLoop) {
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_VEC2_GM_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_VEC2_GM_FLAG);
    }

    uint32_t loopCount = (mDealSize + mSplitSize - 1U) / mSplitSize;
    uint32_t tailSplitSize = mDealSize - (loopCount - 1U) * mSplitSize;
    for (uint32_t i = 0U, dealSize = mSplitSize; i < loopCount; ++i) {
        if (i == (loopCount - 1U)) {
            dealSize = tailSplitSize;
        }
        DealBmm2ResBaseBlock(info, mSplitInfo, i * mSplitSize + mStartRow, dealSize, constInfo.headDim,
                             constInfo.headDim);
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                                uint32_t wsMStart, uint32_t dealRowCount,
                                                                uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> tmp = outputBuff1.Get<T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(tmp, bmm2ResUb, columnCount * dealRowCount);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    uint64_t accumTmpOutNum = CalcAccumOffset(info.bIdx, info.gS1Idx);
    uint64_t offset =
        accumTmpOutNum * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim +              // taskoffset
        info.tndCoreStartKVSplitPos * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim + // 份数offset
        wsMStart * actualColumnCount;                                                                 // m轴offset
    GlobalTensor<T> dst = accumOutGm[offset];
    if (info.actualSingleProcessSInnerSize == 0) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = dealRowCount;
        dataCopyParams.blockLen = actualColumnCount * sizeof(T);
        dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(dst, tmp, dataCopyParams);
    } else {
        matmul::InitOutput<T>(dst, dealRowCount * actualColumnCount, ConstInfo::FLOAT_ZERO);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb,
                                                                   uint32_t wsMStart, uint32_t dealRowCount,
                                                                   uint32_t columnCount, uint32_t actualColumnCount)
{
    if (likely(columnCount == actualColumnCount && ((actualColumnCount * sizeof(OUT_T)) % 32U == 0U))) {
        DataCopy(attentionOutGm[info.attenOutOffset + static_cast<uint64_t>(wsMStart) * actualColumnCount],
                 attenOutUb, dealRowCount * actualColumnCount);
        return;
    }
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[info.attenOutOffset + wsMStart * actualColumnCount], attenOutUb, dataCopyParams);
    return;
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                                 uint32_t wsMStart, uint32_t dealRowCount,
                                                                 uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<OUT_T> tmpBmm2ResCastTensor = outputBuff1.Get<OUT_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双模式
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_RINT, dealRowCount * columnCount);
    } else {
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_ROUND, dealRowCount * columnCount);
    }

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    Bmm2DataCopyOutTrans(info, tmpBmm2ResCastTensor, wsMStart, dealRowCount, columnCount, actualColumnCount);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                             uint32_t wsMStart, uint32_t dealRowCount,
                                                             uint32_t columnCount, uint32_t actualColumnCount)
{
    if constexpr (FLASH_DECODE) {
        if (info.tndIsS2SplitCore) {
            Bmm2FDDataCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        } else {
            Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        }
    } else {
        Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                   uint32_t startRow, uint32_t dealRowCount,
                                                                   uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    uint32_t mStart = mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow;
    uint32_t inOutBaseOffset = mStart * columnCount;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2U + startRow;
    uint32_t curLoopSlot = info.loop % constInfo.preLoadNum;
    uint64_t srcGmOffset = static_cast<uint64_t>(curLoopSlot) * constInfo.bmm2ResUbSize + inOutBaseOffset;

    LocalTensor<MM2_OUT_T> inBufBase = inputBuff1.Get<MM2_OUT_T>();
    uint32_t slotCur = pingpongFlag;
    uint32_t slotPre = pingpongFlag ^ 1U;
    LocalTensor<T> curUb = inBufBase[slotCur * (INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T))];

    if (info.isFirstSInnerLoop && !info.isLastS2Loop) {
        uint32_t evt = SYNC_INPUT_BUF1_FLAG + slotCur;
        WaitFlag<AscendC::HardEvent::V_MTE2>(evt);
        DataCopy(curUb, mm2ResGm[srcGmOffset], vec2ComputeSize);
        SetFlag<AscendC::HardEvent::MTE2_MTE3>(evt);
        WaitFlag<AscendC::HardEvent::MTE2_MTE3>(evt);
        DataCopy(vec2ResGm[srcGmOffset], curUb, vec2ComputeSize);
        SetFlag<AscendC::HardEvent::MTE3_V>(evt);
        WaitFlag<AscendC::HardEvent::MTE3_V>(evt);
        SetFlag<AscendC::HardEvent::V_MTE2>(evt);
        pingpongFlag = slotPre;
        return;
    }

    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + slotCur);
    DataCopy(curUb, mm2ResGm[srcGmOffset], vec2ComputeSize);

    LocalTensor<T> preUb = inBufBase[slotPre * (INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T))];
    if (!info.isFirstSInnerLoop) {
        uint64_t preGmOffset =
            static_cast<uint64_t>((info.loop - 1U) % constInfo.preLoadNum) * constInfo.bmm2ResUbSize + inOutBaseOffset;
        WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + slotPre);
        DataCopy(preUb, vec2ResGm[preGmOffset], vec2ComputeSize);
    }
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    LocalTensor<T> expUb = v0ValidSizeBuff.Get<T>()[256];
    LocalTensor<T> tmpSumUb = v0ValidSizeBuff.Get<T>()[384];
    uint32_t brcbRep = (dealRowCount + 7U) >> 3;
    if (!info.isFirstSInnerLoop) {
        Brcb(expUb, softmaxExpUb[curLoopSlot * (SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)) + baseOffset], brcbRep, {1, 8});
    }
    if (info.isLastS2Loop) {
        Brcb(tmpSumUb, softmaxSumUb[curLoopSlot * (SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)) + baseOffset], brcbRep,
             {1, 8});
    }
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    if (!info.isFirstSInnerLoop) {
        PipeBarrier<PIPE_V>();
        RowMuls(preUb, preUb, expUb, dealRowCount, columnCount, actualColumnCount);
        PipeBarrier<PIPE_V>();
        Add(curUb, curUb, preUb, vec2ComputeSize);
        SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + slotPre);
    }

    if (info.isLastS2Loop) {
        PipeBarrier<PIPE_V>();
        RowDivs(curUb, curUb, tmpSumUb, dealRowCount, columnCount, actualColumnCount);
        PipeBarrier<PIPE_V>();
        Bmm2ResCopyOut(info, curUb, mStart, dealRowCount, columnCount, actualColumnCount);
        SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + slotCur);
    } else {
        uint32_t evt = SYNC_INPUT_BUF1_FLAG + slotCur;
        SetFlag<AscendC::HardEvent::V_MTE3>(evt);
        WaitFlag<AscendC::HardEvent::V_MTE3>(evt);
        DataCopy(vec2ResGm[srcGmOffset], curUb, vec2ComputeSize);
        SetFlag<AscendC::HardEvent::MTE3_V>(evt);
        WaitFlag<AscendC::HardEvent::MTE3_V>(evt);
        SetFlag<AscendC::HardEvent::V_MTE2>(evt);
    }
    pingpongFlag = slotPre;
}
template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub,
                                                      LocalTensor<float> src1Ub, uint32_t dealRowCount,
                                                      uint32_t columnCount, uint32_t actualColumnCount)
{
    // divs by row, 每行的元素除以相同的元素
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] / src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount], src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    uint32_t dtypeMask = FP32_REPEAT_ELEMENT_NUM;
    uint32_t dLoop = actualColumnCount / dtypeMask;
    uint32_t dRemain = actualColumnCount % dtypeMask;

    BinaryRepeatParams repeatParamsDiv;
    repeatParamsDiv.src0BlkStride = 1;
    repeatParamsDiv.src1BlkStride = 0;
    repeatParamsDiv.dstBlkStride = 1;
    repeatParamsDiv.src0RepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    repeatParamsDiv.src1RepStride = 1;
    repeatParamsDiv.dstRepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    uint32_t columnRepeatCount = dLoop;
    if (columnRepeatCount <= dealRowCount) {
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dLoop; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub, dtypeMask, dealRowCount, repeatParamsDiv);
            offset += dtypeMask;
        }
    } else {
        BinaryRepeatParams columnRepeatParams;
        columnRepeatParams.src0BlkStride = 1;
        columnRepeatParams.src1BlkStride = 0;
        columnRepeatParams.dstBlkStride = 1;
        columnRepeatParams.src0RepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
        columnRepeatParams.src1RepStride = 0;
        columnRepeatParams.dstRepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dealRowCount; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub[i * FP32_BLOCK_ELEMENT_NUM], dtypeMask, columnRepeatCount,
                columnRepeatParams);
            offset += columnCount;
        }
    }
    if (dRemain > 0) {
        Div(dstUb[dLoop * dtypeMask], src0Ub[dLoop * dtypeMask], src1Ub, dRemain, dealRowCount, repeatParamsDiv);
    }
}

template <typename SMLAT>
__aicore__ inline void SWAVectorBlock<SMLAT>::RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub,
                                                      LocalTensor<T> src1Ub, uint32_t dealRowCount,
                                                      uint32_t columnCount, uint32_t actualColumnCount)
{
    // muls by row, 每行的元素乘以相同的元素
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] * src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount] src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    // dealRowCount is repeat times, must be less 256
    uint32_t repeatElementNum = FP32_REPEAT_ELEMENT_NUM;
    uint32_t blockElementNum = FP32_BLOCK_ELEMENT_NUM;

    if constexpr (std::is_same<T, half>::value) {
        // 此限制由于每个repeat至多连续读取256B数据
        repeatElementNum = FP32_REPEAT_ELEMENT_NUM * 2; // 256/4 * 2=128
        blockElementNum = FP32_BLOCK_ELEMENT_NUM * 2;   // 32/4 * 2 = 16
    }

    // 每次只能连续读取256B的数据进行计算，故每次只能处理256B/sizeof(dType)=
    // 列方向分dLoop次，每次处理8列数据
    uint32_t dLoop = actualColumnCount / repeatElementNum;
    uint32_t dRemain = actualColumnCount % repeatElementNum;
    // REPEATE_STRIDE_UP_BOUND=256， 此限制由于src0RepStride数据类型为uint8之多256个datablock间距
    if (columnCount < REPEATE_STRIDE_UP_BOUND * blockElementNum) {
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = columnCount / blockElementNum;
        repeatParams.src1RepStride = 1;
        repeatParams.dstRepStride = columnCount / blockElementNum;

        // 如果以列为repeat所处理的次数小于行处理次数，则以列方式处理。反之则以行进行repeat处理
        if (dLoop <= dealRowCount) {
            uint32_t offset = 0;
            for (uint32_t i = 0; i < dLoop; i++) {
                Mul(dstUb[offset], src0Ub[offset], src1Ub, repeatElementNum, dealRowCount, repeatParams);
                offset += repeatElementNum;
            }
        } else {
            BinaryRepeatParams columnRepeatParams;
            columnRepeatParams.src0BlkStride = 1;
            columnRepeatParams.src1BlkStride = 0;
            columnRepeatParams.dstBlkStride = 1;
            columnRepeatParams.src0RepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            columnRepeatParams.src1RepStride = 0;
            columnRepeatParams.dstRepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            for (uint32_t i = 0; i < dealRowCount; i++) {
                Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum,
                    dLoop, columnRepeatParams);
            }
        }

        // 最后一次完成[dealRowCount, dRemain] * [dealRowCount, blockElementNum] 只计算有效部分
        if (dRemain > 0) {
            Mul(dstUb[dLoop * repeatElementNum], src0Ub[dLoop * repeatElementNum], src1Ub, dRemain, dealRowCount,
                repeatParams);
        }
    } else {
        BinaryRepeatParams repeatParams;
        repeatParams.src0RepStride = 8; // 每个repeat为256B数据，正好8个datablock
        repeatParams.src0BlkStride = 1;
        repeatParams.src1RepStride = 0;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = 8;
        repeatParams.dstBlkStride = 1;
        // 每次计算一行，共计算dealRowCount行
        for (uint32_t i = 0; i < dealRowCount; i++) {
            // 计算一行中的dLoop个repeat, 每个repeat计算256/block_size 个data_block
            Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum, dLoop,
                repeatParams);
            //  计算一行中的尾块
            if (dRemain > 0) {
                Mul(dstUb[i * columnCount + dLoop * repeatElementNum],
                    src0Ub[i * columnCount + dLoop * repeatElementNum], src1Ub[i * blockElementNum], dRemain, 1,
                    repeatParams);
            }
        }
    }
}
} // namespace SMLAKernel
#endif
