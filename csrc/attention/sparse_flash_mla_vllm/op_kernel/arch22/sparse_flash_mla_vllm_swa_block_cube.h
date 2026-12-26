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
 * \file sparse_flash_mla_vllm_swa_block_cube.h
 * \brief use 7 buffer for matmul l1, better pipeline
 */
#ifndef SPARSE_FLASH_MLA_VLLM_SWA_BLOCK_CUBE_H
#define SPARSE_FLASH_MLA_VLLM_SWA_BLOCK_CUBE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "sparse_flash_mla_vllm_common_arch22.h"

namespace SMLAKernel {
template <typename SMLAT>
class SWACubeBlock {
public:
    // 中间计算数据类型为float, 高精度模式
    using T = float;
    using Q_T = typename SMLAT::queryType;
    using KV_T = typename SMLAT::kvType;
    using OUT_T = typename SMLAT::outputType;
    using MM_OUT_T = T;

    __aicore__ inline SWACubeBlock(){};
    __aicore__ inline void InitParams(const ConstInfo &constInfo);
    __aicore__ inline void InitMm1GlobalTensor(GlobalTensor<Q_T> queryGm, GlobalTensor<KV_T> oriKvGm,
                                               GlobalTensor<KV_T> cmpKV, GlobalTensor<MM_OUT_T> mm1ResGm);
    __aicore__ inline void InitMm2GlobalTensor(GlobalTensor<KV_T> vec1ResGm, GlobalTensor<MM_OUT_T> mm2ResGm,
                                               GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void InitPageAttentionInfo(GlobalTensor<KV_T> oriKvGm, GlobalTensor<KV_T> kvMergeGm,
                                                 GlobalTensor<int32_t> oriBlockTableGm,
                                                 GlobalTensor<int32_t> cmpBlockTableGm);
    __aicore__ inline void InitBuffers(TPipe *pipe);

    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void ComputeMm1(const RunInfo &info, const MSplitInfo mSplitInfo);
    __aicore__ inline void ComputeMm2(const RunInfo &info, const MSplitInfo mSplitInfo);

private:
    static constexpr bool PAGE_ATTENTION = SMLAT::pageAttention;
    static constexpr int TEMPLATE_MODE = SMLAT::templateMode;
    static constexpr bool FLASH_DECODE = SMLAT::flashDecode;
    static constexpr SMLA_LAYOUT LAYOUT_T = SMLAT::layout;
    static constexpr SMLA_LAYOUT KV_LAYOUT_T = SMLAT::kvLayout;

    static constexpr uint32_t M_SPLIT_SIZE = 128;     // m方向切分
    static constexpr uint32_t N_SPLIT_SIZE = 128;     // n方向切分
    static constexpr uint32_t K_L0_SPLIT_SIZE = 128;  // k方向L0切分
    static constexpr uint32_t K_L1_SPLIT_SIZE = 256;  // k方向L1切分
    static constexpr uint32_t N_WORKSPACE_SIZE = 512; // n方向切分
    static constexpr uint32_t MERGE_CACHE_GM_BUF_NUM = 3;
    static constexpr uint32_t D_SPLIT_SIZE = 256; // d轴切分

    static constexpr uint32_t L1_BLOCK_SIZE = (64 * 512 * sizeof(Q_T));
    static constexpr uint32_t L1_BLOCK_OFFSET = 64 * 512;

    static constexpr uint32_t L0A_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0B_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0C_PP_SIZE = (64 * 1024);

    // mte2 <> mte1 EventID
    // L1 3buf, 使用3个eventId
    static constexpr uint32_t L1_EVENT0 = EVENT_ID2;
    static constexpr uint32_t L1_EVENT1 = EVENT_ID3;
    static constexpr uint32_t L1_EVENT2 = EVENT_ID4;
    static constexpr uint32_t L1_EVENT3 = EVENT_ID5;
    static constexpr uint32_t L1_EVENT4 = EVENT_ID6;
    static constexpr uint32_t L1_EVENT5 = EVENT_ID7;
    static constexpr uint32_t L1_EVENT6 = EVENT_ID1;

    // m <> mte1 EventID
    static constexpr uint32_t L0AB_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0AB_EVENT1 = EVENT_ID4;
    static constexpr uint32_t L0A_EVENT = EVENT_ID5;
    static constexpr uint32_t L1_EVENT7 = EVENT_ID0;

    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true};
    static constexpr IsResetLoad3dConfig LOAD3DV2_FAST = {false, false};
    static constexpr uint32_t mte21QPIds[4] = {L1_EVENT0, L1_EVENT1, L1_EVENT2, L1_EVENT3}; // mte12复用
    static constexpr uint32_t mte21KVIds[4] = {L1_EVENT4, L1_EVENT5, L1_EVENT6, L1_EVENT7};

    ConstInfo constInfo{};

    uint32_t qpL1BufIter = 0;
    uint32_t kvL1BufIter = -1;
    uint32_t abL0BufIter = 0;
    uint32_t cL0BufIter = 0;

    uint32_t fmatrixLeftH_ = 0U;
    uint32_t fmatrixRightH_ = 0U;
    bool l0aDirty_ = false;

    uint32_t paOriCacheBIdx_ = 0xFFFFFFFFU;
    uint32_t paOriCacheBlk0_ = 0xFFFFFFFFU;
    uint64_t paOriCachePhys0_ = 0ULL;
    uint32_t paOriCacheBlk1_ = 0xFFFFFFFFU;
    uint64_t paOriCachePhys1_ = 0ULL;

    // 2-slot ping-pong L1 ori_kv cache for mL1Loops==1 (swa_dspark M=64, S2<=128 -> ZERO MTE2 in MM2!)
    bool swaL1InUse_[2] = {false, false};
    uint32_t swaL1Loop_[2] = {0xFFFFFFFFU, 0xFFFFFFFFU};
    uint32_t swaL1NSize_[2] = {0U, 0U};

    // mm1
    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<MM_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<KV_T> oriKvGm;
    GlobalTensor<KV_T> cmpKvGm;

    // mm2
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<MM_OUT_T> mm2ResGm;
    GlobalTensor<OUT_T> attentionOutGm;

    // block_table
    GlobalTensor<int32_t> oriBlockTableGm;
    GlobalTensor<int32_t> cmpBlockTableGm;

    TBuf<TPosition::A1> bufQPL1;
    TBuf<TPosition::A1> bufKVL1;
    TBuf<TPosition::A2> tmpBufL0A;
    TBuf<TPosition::B2> tmpBufL0B;
    TBuf<TPosition::CO1> tmpBufL0C;

    LocalTensor<Q_T> l1QPTensor;
    LocalTensor<Q_T> l1KVTensor;
    LocalTensor<KV_T> aL0TensorPingPong;
    LocalTensor<KV_T> bL0TensorPingPong;
    LocalTensor<MM_OUT_T> cL0TensorPingPong;

    // L0AB m <> mte1 EventID
    __aicore__ inline uint32_t Mte1MmABEventId(uint32_t idx)
    {
        return (L0AB_EVENT0 + idx);
    }

    __aicore__ inline uint32_t GetQPL1RealIdx(uint32_t mIdx, uint32_t k1Idx)
    {
        uint32_t idxMap[] = {0, 2}; // 确保0块和1块连在一起, 2和3块连在一起, 来保证同一m块的地址相连
        return idxMap[mIdx % 2] + k1Idx;
    }

    __aicore__ inline void CopyGmToL1(LocalTensor<KV_T> &l1Tensor, GlobalTensor<KV_T> &gmSrcTensor, uint32_t srcN,
                                      uint32_t srcD, uint32_t srcDstride);
    __aicore__ inline void CopyInMm1AToL1(LocalTensor<KV_T> &aL1Tensor, const RunInfo &info, uint32_t mSeqIdx,
                                          uint32_t mSizeAct, uint32_t headSize, uint32_t headOffset);
    __aicore__ inline void CopyInMm2AToL1(LocalTensor<KV_T> &aL1Tensor, const RunInfo &info, uint32_t mSeqIdx,
                                          uint32_t subMSizeAct, uint32_t nSize, uint32_t nOffset);
    __aicore__ inline void LoadDataMm1A(LocalTensor<KV_T> &aL0Tensor, LocalTensor<KV_T> &aL1Tensor, uint32_t idx,
                                        uint32_t kSplitSize, uint32_t mSize, uint32_t kSize);
    __aicore__ inline void LoadDataMm1B(LocalTensor<KV_T> &bL0Tensor, LocalTensor<KV_T> &bL1Tensor, uint32_t idx,
                                        uint32_t kSplitSize, uint32_t kSize, uint32_t nSize);

    __aicore__ inline void EnsureFmatrixLeft(uint32_t mAlign)
    {
        uint32_t h = mAlign >> 4;
        if (unlikely(fmatrixLeftH_ != h)) {
            constexpr uint8_t padList[4] = {0, 0, 0, 255};
            SetFmatrix(static_cast<uint16_t>(h), static_cast<uint16_t>(16), padList, FmatrixMode::FMATRIX_LEFT);
            fmatrixLeftH_ = h;
        }
    }

    __aicore__ inline void EnsureFmatrixRight(uint32_t kAlign)
    {
        uint32_t h = kAlign >> 4;
        if (unlikely(fmatrixRightH_ != h)) {
            constexpr uint8_t padList[4] = {0, 0, 0, 255};
            SetFmatrix(static_cast<uint16_t>(h), static_cast<uint16_t>(16), padList, FmatrixMode::FMATRIX_RIGHT);
            fmatrixRightH_ = h;
        }
    }

    __aicore__ inline uint64_t GetOriPhysBlock(uint32_t bIdx, uint32_t blkIdx)
    {
        if (likely(bIdx == paOriCacheBIdx_)) {
            if (likely(blkIdx == paOriCacheBlk0_)) return paOriCachePhys0_;
            if (likely(blkIdx == paOriCacheBlk1_)) return paOriCachePhys1_;
        } else {
            paOriCacheBIdx_ = bIdx;
            paOriCacheBlk0_ = 0xFFFFFFFFU;
            paOriCacheBlk1_ = 0xFFFFFFFFU;
        }
        uint64_t phys = static_cast<uint64_t>(
            oriBlockTableGm.GetValue(static_cast<uint64_t>(bIdx) * constInfo.oriMaxBlockNumPerBatch + blkIdx));
        paOriCacheBlk0_ = paOriCacheBlk1_;
        paOriCachePhys0_ = paOriCachePhys1_;
        paOriCacheBlk1_ = blkIdx;
        paOriCachePhys1_ = phys;
        return phys;
    }

    __aicore__ inline void CopyOriPAToL1Fast(LocalTensor<KV_T> &dstL1, uint32_t bIdx, uint32_t n2Idx,
                                             uint64_t curS2Offset, uint32_t totalRows, uint32_t rowAlign,
                                             uint32_t dStart, uint32_t dLen)
    {
        uint32_t bs = static_cast<uint32_t>(constInfo.paOriBlockSize);
        uint32_t copyFinish = 0U;
        uint64_t n2Base = static_cast<uint64_t>(n2Idx) * constInfo.headDim * bs + dStart;
        while (copyFinish < totalRows) {
            uint32_t blkIdx;
            uint32_t rem;
            if (likely(bs == 128U)) {
                blkIdx = static_cast<uint32_t>(curS2Offset >> 7);
                rem = static_cast<uint32_t>(curS2Offset & 127ULL);
            } else if (bs == 64U) {
                blkIdx = static_cast<uint32_t>(curS2Offset >> 6);
                rem = static_cast<uint32_t>(curS2Offset & 63ULL);
            } else {
                blkIdx = static_cast<uint32_t>(curS2Offset / bs);
                rem = static_cast<uint32_t>(curS2Offset % bs);
            }
            uint32_t copyRows = bs - rem;
            if (copyFinish + copyRows > totalRows) copyRows = totalRows - copyFinish;
            uint64_t physBlk = GetOriPhysBlock(bIdx, blkIdx);
            uint64_t gmOff = physBlk * constInfo.oriKvStride0 + n2Base + static_cast<uint64_t>(rem) * constInfo.headDim;
            LocalTensor<KV_T> kDst = dstL1[copyFinish * 16U];
            GlobalTensor<KV_T> kSrc = oriKvGm[gmOff];
            DataCopyGmNDToL1<KV_T>(kDst, kSrc, copyRows, rowAlign, dLen, constInfo.headDim);
            copyFinish += copyRows;
            curS2Offset += copyRows;
        }
    }

    __aicore__ inline void LoadA3DFast(LocalTensor<KV_T> &aL0, LocalTensor<KV_T> &aL1Src,
                                       uint32_t mAlign, uint32_t kAlign)
    {
        LoadData3DParamsV2<KV_T> pA;
        pA.l1H = mAlign >> 4;
        pA.l1W = 16;
        pA.padList[0] = 0; pA.padList[1] = 0; pA.padList[2] = 0; pA.padList[3] = 255;
        pA.mExtension = mAlign;
        pA.kExtension = kAlign;
        pA.mStartPt = 0;
        pA.kStartPt = 0;
        pA.strideW = 1; pA.strideH = 1;
        pA.filterW = 1; pA.filterSizeW = false;
        pA.filterH = 1; pA.filterSizeH = false;
        pA.dilationFilterW = 1; pA.dilationFilterH = 1;
        pA.enTranspose = 0;
        pA.fMatrixCtrl = 0;
        pA.channelSize = kAlign;
        LoadData<KV_T, LOAD3DV2_FAST>(aL0, aL1Src, pA);
    }

    __aicore__ inline void LoadBTransFast(LocalTensor<KV_T> &bL0, LocalTensor<KV_T> &bL1Src,
                                          uint32_t kAlign, uint32_t nAlign)
    {
        if (unlikely(kAlign == 16U)) {
            LoadData2DParams p2;
            p2.startIndex = 0;
            p2.repeatTimes = static_cast<uint8_t>(nAlign >> 4);
            p2.srcStride = 1;
            p2.dstGap = 0;
            p2.ifTranspose = true;
            LoadData(bL0, bL1Src, p2);
            return;
        }
        EnsureFmatrixRight(kAlign);
        LoadData3DParamsV2<KV_T> pB;
        pB.l1H = kAlign >> 4;
        pB.l1W = 16;
        pB.padList[0] = 0; pB.padList[1] = 0; pB.padList[2] = 0; pB.padList[3] = 255;
        pB.mExtension = kAlign;
        pB.kExtension = nAlign;
        pB.mStartPt = 0;
        pB.kStartPt = 0;
        pB.strideW = 1; pB.strideH = 1;
        pB.filterW = 1; pB.filterSizeW = false;
        pB.filterH = 1; pB.filterSizeH = false;
        pB.dilationFilterW = 1; pB.dilationFilterH = 1;
        pB.enTranspose = 1;
        pB.fMatrixCtrl = 1;
        pB.channelSize = nAlign;
        LoadData<KV_T, LOAD3DV2_FAST>(bL0, bL1Src, pB);
    }

    __aicore__ inline void ReleaseSwaL1Cache(uint32_t slot)
    {
        if (swaL1InUse_[slot]) {
            SetFlag<HardEvent::MTE1_MTE2>(mte21KVIds[slot * 2U]);
            SetFlag<HardEvent::MTE1_MTE2>(mte21KVIds[slot * 2U + 1U]);
            swaL1InUse_[slot] = false;
        }
    }

    __aicore__ inline void ReleaseAllSwaL1Cache()
    {
        ReleaseSwaL1Cache(0U);
        ReleaseSwaL1Cache(1U);
    }

    __aicore__ inline void DrainL0AForFallback()
    {
        if (unlikely(l0aDirty_)) {
            WaitFlag<HardEvent::M_MTE1>(L0A_EVENT);
            SetFlag<HardEvent::M_MTE1>(L0A_EVENT);
            l0aDirty_ = false;
        }
    }
};

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::InitParams(const ConstInfo &constInfo)
{
    this->constInfo = constInfo;
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::InitMm1GlobalTensor(GlobalTensor<Q_T> queryGm, GlobalTensor<KV_T> oriKvGm,
                                                                GlobalTensor<KV_T> cmpKvGm,
                                                                GlobalTensor<MM_OUT_T> mm1ResGm)
{
    // mm1
    this->queryGm = queryGm;
    this->oriKvGm = oriKvGm;
    if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
        this->cmpKvGm = cmpKvGm;
    }
    this->mm1ResGm = mm1ResGm;
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::InitMm2GlobalTensor(GlobalTensor<KV_T> vec1ResGm,
                                                                GlobalTensor<MM_OUT_T> mm2ResGm,
                                                                GlobalTensor<OUT_T> attentionOutGm)
{
    // mm2
    this->vec1ResGm = vec1ResGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::InitPageAttentionInfo(GlobalTensor<KV_T> oriKvGm,
                                                                  GlobalTensor<KV_T> kvMergeGm,
                                                                  GlobalTensor<int32_t> oriBlockTableGm,
                                                                  GlobalTensor<int32_t> cmpBlockTableGm)
{
    this->oriKvGm = oriKvGm;
    this->kvMergeGm_ = kvMergeGm;
    this->oriBlockTableGm = oriBlockTableGm;
    if constexpr (TEMPLATE_MODE == HCA_TEMPLATE) {
        this->cmpBlockTableGm = cmpBlockTableGm;
    }
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::InitBuffers(TPipe *pipe)
{
    pipe->InitBuffer(bufQPL1, L1_BLOCK_SIZE * 4);
    l1QPTensor = bufQPL1.Get<Q_T>();
    pipe->InitBuffer(bufKVL1, L1_BLOCK_SIZE * 4); // 256KB (512KB total L1)
    l1KVTensor = bufKVL1.Get<KV_T>();
    // L0A
    pipe->InitBuffer(tmpBufL0A, L0A_PP_SIZE * 2); // 64K
    aL0TensorPingPong = tmpBufL0A.Get<KV_T>();
    // L0B
    pipe->InitBuffer(tmpBufL0B, L0B_PP_SIZE * 2); // 64K
    bL0TensorPingPong = tmpBufL0B.Get<KV_T>();
    // L0C
    pipe->InitBuffer(tmpBufL0C, L0C_PP_SIZE * 2); // 128K
    cL0TensorPingPong = tmpBufL0C.Get<MM_OUT_T>();
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::AllocEventID()
{
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT2);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT3);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT4);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT5);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT6);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT7);
    SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0AB_EVENT1);
    SetFlag<HardEvent::M_MTE1>(L0A_EVENT);
    SetLoadDataPaddingValue<KV_T>(static_cast<KV_T>(0));
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::FreeEventID()
{
    ReleaseAllSwaL1Cache();
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT1);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT2);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT3);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT4);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT5);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT6);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT7);
    WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT1);
    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT);
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::CopyGmToL1(LocalTensor<KV_T> &l1Tensor, GlobalTensor<KV_T> &gmSrcTensor,
                                                       uint32_t srcN, uint32_t srcD, uint32_t srcDstride)
{
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = srcN; // 行数
    nd2nzPara.dValue = srcD;
    nd2nzPara.srcDValue = srcDstride;
    nd2nzPara.dstNzC0Stride = (srcN + 15) / 16 * 16; // 对齐到16 单位block
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    DataCopy(l1Tensor, gmSrcTensor, nd2nzPara);
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::CopyInMm1AToL1(LocalTensor<KV_T> &l1Tensor, const RunInfo &info,
                                                           uint32_t mSeqIdx, uint32_t mSizeAct, uint32_t headSize,
                                                           uint32_t headOffset)
{
    auto srcGm = queryGm[info.tensorAOffset + mSeqIdx * constInfo.headDim + headOffset];
    CopyGmToL1(l1Tensor, srcGm, mSizeAct, headSize, constInfo.headDim);
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::LoadDataMm1A(LocalTensor<KV_T> &aL0Tensor, LocalTensor<KV_T> &aL1Tensor,
                                                         uint32_t idx, uint32_t kSplitSize, uint32_t mSize,
                                                         uint32_t kSize)
{
    LocalTensor<KV_T> srcTensor = aL1Tensor[mSize * kSplitSize * idx];
    LoadData3DParamsV2<KV_T> loadData3DParams;
    // SetFmatrixParams
    loadData3DParams.l1H = mSize / 16; // Hin=M1=8
    loadData3DParams.l1W = 16;         // Win=M0
    loadData3DParams.padList[0] = 0;
    loadData3DParams.padList[1] = 0;
    loadData3DParams.padList[2] = 0;
    loadData3DParams.padList[3] = 255; // 尾部数据不影响滑窗的结果

    // SetLoadToA0Params
    loadData3DParams.mExtension = mSize; // M
    loadData3DParams.kExtension = kSize; // K
    loadData3DParams.mStartPt = 0;
    loadData3DParams.kStartPt = 0;
    loadData3DParams.strideW = 1;
    loadData3DParams.strideH = 1;
    loadData3DParams.filterW = 1;
    loadData3DParams.filterSizeW = (1 >> 8) & 255;
    loadData3DParams.filterH = 1;
    loadData3DParams.filterSizeH = (1 >> 8) & 255;
    loadData3DParams.dilationFilterW = 1;
    loadData3DParams.dilationFilterH = 1;
    loadData3DParams.enTranspose = 0;
    loadData3DParams.fMatrixCtrl = 0;
    loadData3DParams.channelSize = kSize; // Cin=K
    EnsureFmatrixLeft(mSize);
    LoadData<KV_T, LOAD3DV2_FAST>(aL0Tensor, srcTensor, loadData3DParams);
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::LoadDataMm1B(LocalTensor<KV_T> &l0Tensor, LocalTensor<KV_T> &l1Tensor,
                                                         uint32_t idx, uint32_t kSplitSize, uint32_t kSize,
                                                         uint32_t nSize)
{
    // N 方向全载
    LocalTensor<KV_T> srcTensor = l1Tensor[nSize * kSplitSize * idx];
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes = (nSize + 15) / 16 * kSize / (32 / sizeof(KV_T));
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    LoadData(l0Tensor, srcTensor, loadData2DParams);
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::CopyInMm2AToL1(LocalTensor<KV_T> &aL1Tensor, const RunInfo &info,
                                                           uint32_t mSeqIdx, uint32_t subMSizeAct, uint32_t nSize,
                                                           uint32_t nOffset)
{
    auto srcGm = vec1ResGm[(info.loop % constInfo.preLoadNum) * constInfo.mmResUbSize +
                           mSeqIdx * info.actualSingleProcessSInnerSizeAlign + nOffset];
    CopyGmToL1(aL1Tensor, srcGm, subMSizeAct, nSize, info.actualSingleProcessSInnerSizeAlign);
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::ComputeMm1(const RunInfo &info, const MSplitInfo mSplitInfo)
{
    uint32_t mSize = mSplitInfo.nBufferDealM;
    uint32_t mL1Size = M_SPLIT_SIZE;
    uint32_t mL1SizeAlign = SMLAAlign(M_SPLIT_SIZE, 16);
    uint32_t mL1Loops = CeilDiv(mSize, M_SPLIT_SIZE);

    uint32_t nSize = info.actualSingleProcessSInnerSize;
    uint32_t nL1Size = N_SPLIT_SIZE;
    uint32_t nL1SizeAlign = SMLAAlign(N_SPLIT_SIZE, 16);
    uint32_t nL1Loops = CeilDiv(nSize, N_SPLIT_SIZE);

    uint32_t kSize = 512;
    uint32_t kL1Size = 256;
    uint32_t kL1Loops = 2;
    uint32_t kL0Size = 128;
    uint32_t kL0Loops = CeilDiv(kL1Size, kL0Size);

    LocalTensor<KV_T> bL1Tensor;
    LocalTensor<KV_T> kTensor;
    uint32_t ka = 0, kb = 0;
    uint32_t copyRowCnt = 0;
    uint32_t copyRowCntTmp = 0;

    if (info.isOriOnly && !info.isOriCmpMix && mL1Loops == 1U && constInfo.headDim == 512U &&
        nSize > 0U && nSize <= 128U) {
        uint32_t mL1Size = mSize;
        uint32_t mL1SizeAlign = SMLAAlign(mL1Size, 16U);
        uint32_t nL1Size = nSize;
        uint32_t nL1SizeAlign = SMLAAlign(nL1Size, 16U);
        uint32_t slot = info.loop & 1U;
        ReleaseSwaL1Cache(slot);

        LocalTensor<Q_T> qL1 = l1QPTensor[0]; // [0..128KB)
        LocalTensor<KV_T> kvCacheSlot = l1KVTensor[(slot * 2U) * L1_BLOCK_OFFSET]; // 128KB slot in bufKVL1

        WaitFlag<HardEvent::MTE1_MTE2>(mte21QPIds[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(mte21QPIds[1]);
        CopyInMm1AToL1(qL1, info, mSplitInfo.nBufferStartM, mL1Size, 512U, 0U);
        SetFlag<HardEvent::MTE2_MTE1>(mte21QPIds[0]);

        WaitFlag<HardEvent::MTE1_MTE2>(mte21KVIds[slot * 2U]);
        WaitFlag<HardEvent::MTE1_MTE2>(mte21KVIds[slot * 2U + 1U]);
        if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
            if (constInfo.hasOriSparseIndices) {
                uint64_t mergeBase = static_cast<uint64_t>(info.cmpLoop % MERGE_CACHE_GM_BUF_NUM) *
                                     N_WORKSPACE_SIZE * 512ULL;
                GlobalTensor<KV_T> srcGm = kvMergeGm_[mergeBase];
                DataCopyGmNDToL1<KV_T>(kvCacheSlot, srcGm, nL1Size, nL1SizeAlign, 512U, 512U);
            } else {
                uint64_t curS2Offset = static_cast<uint64_t>(info.s2Idx) * constInfo.s2BaseSize + info.s2StartPoint;
                CopyOriPAToL1Fast(kvCacheSlot, info.bIdx, info.n2Idx, curS2Offset, nL1Size, nL1SizeAlign, 0U, 512U);
            }
        } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
            Nd2NzParams nd2nzPara{1, static_cast<uint16_t>(nL1Size), 512U, 0,
                                  static_cast<uint16_t>(constInfo.headDim), static_cast<uint16_t>(nL1SizeAlign), 1, 0};
            uint32_t seqStride = constInfo.kvHeadNum * constInfo.headDim;
            uint64_t batchStride = (constInfo.oriKvStride0 == 0) ?
                static_cast<uint64_t>(constInfo.kvSeqSize) * seqStride : constInfo.oriKvStride0;
            uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)info.s2StartPoint * seqStride +
                              (uint64_t)info.n2Idx * constInfo.headDim;
            DataCopy(kvCacheSlot, oriKvGm[offset], nd2nzPara);
        } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
            uint64_t curS2Offset = static_cast<uint64_t>(info.s2Idx) * static_cast<uint64_t>(constInfo.s2BaseSize) + info.s2StartPoint;
            Nd2NzParams nd2nzPara{1, static_cast<uint16_t>(nL1Size), 512U, 0,
                                  static_cast<uint16_t>(constInfo.headDim), static_cast<uint16_t>(nL1SizeAlign), 1, 0};
            DataCopy(kvCacheSlot, oriKvGm[info.tensorBOffset + curS2Offset * constInfo.headDim], nd2nzPara);
        }
        SetFlag<HardEvent::MTE2_MTE1>(mte21KVIds[slot * 2U]);

        EnsureFmatrixLeft(mL1SizeAlign);
        WaitFlag<HardEvent::MTE2_MTE1>(mte21QPIds[0]);
        WaitFlag<HardEvent::MTE2_MTE1>(mte21KVIds[slot * 2U]);
        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT);

        LocalTensor cL0Tensor = cL0TensorPingPong[(cL0BufIter & 1U) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];
        for (uint32_t k = 0U; k < 4U; ++k) {
            WaitFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter & 1U));
            LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(abL0BufIter & 1U) * (L0A_PP_SIZE / sizeof(KV_T))];
            LocalTensor<KV_T> aL1Src = qL1[k * mL1SizeAlign * 128U];
            LoadA3DFast(aL0Tensor, aL1Src, mL1SizeAlign, 128U);
            LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(abL0BufIter & 1U) * (L0B_PP_SIZE / sizeof(KV_T))];
            LoadDataMm1B(bL0Tensor, kvCacheSlot, k, 128U, 128U, nL1SizeAlign);
            SetFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter & 1U));
            WaitFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter & 1U));

            MmadParams mmadParams;
            mmadParams.m = mL1SizeAlign;
            mmadParams.n = nL1SizeAlign;
            mmadParams.k = 128U;
            mmadParams.cmatrixInitVal = (k == 0U);
            mmadParams.cmatrixSource = false;
            mmadParams.unitFlag = (k == 3U) ? 0b11 : 0b10;
            Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
            if ((mmadParams.m / 16U) * (mmadParams.n / 16U) < 10U) PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter & 1U));
            abL0BufIter++;
        }
        SetFlag<HardEvent::M_MTE1>(L0A_EVENT);
        l0aDirty_ = true;
        SetFlag<HardEvent::MTE1_MTE2>(mte21QPIds[0]);
        SetFlag<HardEvent::MTE1_MTE2>(mte21QPIds[1]);

        FixpipeParamsV220 fixParams;
        fixParams.nSize = nL1SizeAlign;
        fixParams.mSize = mL1SizeAlign;
        fixParams.srcStride = mL1SizeAlign;
        fixParams.dstStride = info.actualSingleProcessSInnerSizeAlign;
        fixParams.unitFlag = 0b11;
        fixParams.ndNum = 1;
        Fixpipe(mm1ResGm[(info.loop % (constInfo.preLoadNum)) * constInfo.mmResUbSize +
                         static_cast<uint64_t>(mSplitInfo.nBufferStartM) * info.actualSingleProcessSInnerSizeAlign],
                cL0Tensor, fixParams);
        cL0BufIter++;

        swaL1InUse_[slot] = true;
        swaL1Loop_[slot] = info.loop;
        swaL1NSize_[slot] = nSize;
        return;
    }

    ReleaseAllSwaL1Cache();
    DrainL0AForFallback();
    // L1 切n切k (Stock nL1-outer, kL1-middle, mL1-inner with 4-slot bufKVL1, CopyOriPAToL1Fast, LOAD3DV2_FAST)
    for (uint32_t nL1 = 0; nL1 < nL1Loops; nL1++) { // L1切n, 512/128=4
        if (nL1 == (nL1Loops - 1)) {
            // 尾块重新计算size
            nL1Size = nSize - (nL1Loops - 1) * N_SPLIT_SIZE;
            nL1SizeAlign = SMLAAlign(nL1Size, 16);
        }

        for (uint32_t kL1 = 0; kL1 < kL1Loops; kL1++) {
            kvL1BufIter++;
            uint32_t kb = kvL1BufIter & 3U;
            WaitFlag<HardEvent::MTE1_MTE2>(mte21KVIds[kb]);
            // 从k当中取当前的块
            bL1Tensor = l1KVTensor[kb * L1_BLOCK_OFFSET];
            uint32_t copyFinishRowCnt = 0;

            if (info.isOriOnly) {
                if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
                    uint64_t curS2Offset = static_cast<uint64_t>(info.s2Idx) * constInfo.s2BaseSize +
                                           info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                    uint32_t copyFinishRowCnt = 0;
                    LocalTensor<KV_T> kTensor;
                    uint32_t copyRowCnt = 0;

                    if (constInfo.hasOriSparseIndices) {
                        uint64_t mergeBase = static_cast<uint64_t>(info.cmpLoop % MERGE_CACHE_GM_BUF_NUM) *
                                             N_WORKSPACE_SIZE * constInfo.headDim;
                        uint64_t mergeOffset = mergeBase +
                                               static_cast<uint64_t>(nL1 * N_SPLIT_SIZE) * constInfo.headDim +
                                               kL1 * D_SPLIT_SIZE;
                        GlobalTensor<KV_T> mergeSrcGm = kvMergeGm_[mergeOffset];
                        DataCopyGmNDToL1<KV_T>(bL1Tensor, mergeSrcGm, nL1Size, nL1SizeAlign, D_SPLIT_SIZE,
                                               constInfo.headDim);
                    } else
                        {
                            CopyOriPAToL1Fast(bL1Tensor, info.bIdx, info.n2Idx, curS2Offset, nL1Size, nL1SizeAlign,
                                              kL1 * 256U, 256U);
                        }
                } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
                    Nd2NzParams nd2nzPara;
                    nd2nzPara.ndNum = 1;
                    nd2nzPara.nValue = nL1Size;      // 行数
                    nd2nzPara.dValue = D_SPLIT_SIZE; // 256
                    nd2nzPara.srcDValue = constInfo.headDim;
                    nd2nzPara.dstNzC0Stride = nL1SizeAlign;
                    nd2nzPara.dstNzNStride = 1;
                    nd2nzPara.srcNdMatrixStride = 0;
                    nd2nzPara.dstNzMatrixStride = 0;

                    uint32_t headStride = constInfo.headDim;
                    uint32_t seqStride = constInfo.kvHeadNum * constInfo.headDim;
                    uint64_t batchStride = (constInfo.oriKvStride0 == 0) ?
                                               static_cast<uint64_t>(constInfo.kvSeqSize) * seqStride :
                                               constInfo.oriKvStride0;

                    uint64_t curS2 = info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                    uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)curS2 * seqStride +
                                      (uint64_t)info.n2Idx * headStride + kL1 * D_SPLIT_SIZE;
                    DataCopy(bL1Tensor, oriKvGm[offset], nd2nzPara);
                } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
                    uint64_t curS2Offset =
                        static_cast<uint64_t>(info.s2Idx) * static_cast<uint64_t>(constInfo.s2BaseSize) +
                        info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                    Nd2NzParams nd2nzPara;
                    nd2nzPara.ndNum = 1;
                    nd2nzPara.nValue = nL1Size;
                    nd2nzPara.dValue = constInfo.headDim >> 1;
                    nd2nzPara.srcDValue = constInfo.headDim;
                    nd2nzPara.dstNzC0Stride = nL1SizeAlign;
                    nd2nzPara.dstNzNStride = 1;
                    nd2nzPara.srcNdMatrixStride = 0;
                    nd2nzPara.dstNzMatrixStride = 0;
                    DataCopy(bL1Tensor,
                             oriKvGm[info.tensorBOffset + curS2Offset * constInfo.headDim + kL1 * D_SPLIT_SIZE],
                             nd2nzPara);
                }
            } else if (info.isOriCmpMix) {
                uint32_t cumNl1LoopSize = nL1 * N_SPLIT_SIZE;
                uint32_t oriSizeCur = (info.actualSingleProcessSInnerOriSize < cumNl1LoopSize) ?
                                          0 :
                                          (info.actualSingleProcessSInnerOriSize - cumNl1LoopSize);
                oriSizeCur = (oriSizeCur > nL1Size) ? nL1Size : oriSizeCur;
                uint32_t cmpSizeCur = nL1Size - oriSizeCur;
                cmpSizeCur = (cmpSizeCur < info.actualSingleProcessSInnerCmpSize) ?
                                 cmpSizeCur :
                                 info.actualSingleProcessSInnerCmpSize;
                if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
                    LocalTensor<KV_T> kTensor;
                    uint32_t copyRowCnt = 0;

                    if (oriSizeCur > 0) {
                        uint32_t copyFinishRowCnt = 0;
                        uint64_t curS2Offset = info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                        while (copyFinishRowCnt < oriSizeCur) {
                            // 由于ori_left的存在， 即使第一块搬运也可能并非是pa_block的零点位
                            copyRowCnt = constInfo.paOriBlockSize - curS2Offset % constInfo.paOriBlockSize;
                            if (copyFinishRowCnt + copyRowCnt > oriSizeCur) {
                                copyRowCnt = oriSizeCur - copyFinishRowCnt;
                            }
                            Position startPos;
                            startPos.bIdx = info.bIdx;
                            startPos.n2Idx = info.n2Idx;
                            startPos.s2Idx = curS2Offset;
                            // 256、32等待7buf命名更改
                            startPos.dIdx = kL1 * 256; // mm1 右矩阵 bn2s2d, d为k轴不切; mm2 右矩阵, s2为k轴, d轴切分
                            PAShape shape;
                            shape.blockSize = constInfo.paOriBlockSize;
                            shape.headNum = constInfo.kvHeadNum;
                            shape.headDim = constInfo.headDim;
                            shape.kvStride = constInfo.oriKvStride0;
                            shape.actHeadDim = 256;
                            shape.maxblockNumPerBatch = constInfo.oriMaxBlockNumPerBatch;
                            shape.copyRowNum = copyRowCnt;
                            shape.copyRowNumAlign = nL1SizeAlign;
                            kTensor = bL1Tensor[copyFinishRowCnt * 16];
                            DataCopyPA<KV_T>(kTensor, oriKvGm, oriBlockTableGm, shape, startPos);
                            // 更新循环变量
                            copyFinishRowCnt += copyRowCnt;
                            curS2Offset += copyRowCnt;
                        }
                    }
                    if (cmpSizeCur > 0) {
                        uint32_t cmpMixsizeCur = N_SPLIT_SIZE - info.actualSingleProcessSInnerOriSize % N_SPLIT_SIZE;
                        uint32_t oriOnlyLoopTimes = info.actualSingleProcessSInnerOriSize / N_SPLIT_SIZE;
                        uint32_t cmpLoopTimes = nL1 - oriOnlyLoopTimes;
                        uint64_t curS2Offset =
                            (cmpLoopTimes == 0) ?
                                0 :
                                (cmpMixsizeCur + static_cast<uint64_t>(cmpLoopTimes - 1) * N_SPLIT_SIZE);
                        uint32_t copyFinishRowCnt = 0;
                        while (copyFinishRowCnt < cmpSizeCur) {
                            // 由于ori_left的存在， 即使第一块搬运也可能并非是pa_block的零点位
                            copyRowCnt = constInfo.paCmpBlockSize - curS2Offset % constInfo.paCmpBlockSize;
                            if (copyFinishRowCnt + copyRowCnt > cmpSizeCur) {
                                copyRowCnt = cmpSizeCur - copyFinishRowCnt;
                            }
                            Position startPos;
                            startPos.bIdx = info.bIdx;
                            startPos.n2Idx = info.n2Idx;
                            startPos.s2Idx = curS2Offset;
                            // 256、32等待7buf命名更改
                            startPos.dIdx = kL1 * 256; // mm1 右矩阵 bn2s2d, d为k轴不切; mm2 右矩阵, s2为k轴, d轴切分
                            PAShape shape;
                            shape.blockSize = constInfo.paCmpBlockSize;
                            shape.headNum = constInfo.kvHeadNum;
                            shape.headDim = constInfo.headDim;
                            shape.kvStride = constInfo.cmpKvStride0;
                            shape.actHeadDim = 256;
                            shape.maxblockNumPerBatch = constInfo.cmpMaxBlockNumPerBatch;
                            shape.copyRowNum = copyRowCnt;
                            shape.copyRowNumAlign = nL1SizeAlign;
                            kTensor = bL1Tensor[copyFinishRowCnt * 16 + oriSizeCur * 16];
                            DataCopyPA<KV_T>(kTensor, cmpKvGm, cmpBlockTableGm, shape, startPos);
                            // 更新循环变量
                            copyFinishRowCnt += copyRowCnt;
                            curS2Offset += copyRowCnt;
                        }
                    }
                } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
                    Nd2NzParams nd2nzPara;
                    nd2nzPara.ndNum = 1;
                    nd2nzPara.nValue = nL1Size;      // 行数
                    nd2nzPara.dValue = D_SPLIT_SIZE; // 256
                    nd2nzPara.srcDValue = constInfo.headDim;
                    nd2nzPara.dstNzC0Stride = nL1SizeAlign;
                    nd2nzPara.dstNzNStride = 1;
                    nd2nzPara.srcNdMatrixStride = 0;
                    nd2nzPara.dstNzMatrixStride = 0;

                    uint32_t headStride = constInfo.headDim;
                    uint32_t seqStride = constInfo.kvHeadNum * constInfo.headDim;
                    if (oriSizeCur > 0) {
                        nd2nzPara.nValue = oriSizeCur;
                        uint64_t batchStride = (constInfo.oriKvStride0 == 0) ?
                                                   static_cast<uint64_t>(constInfo.kvSeqSize) * seqStride :
                                                   constInfo.oriKvStride0;
                        uint64_t curS2 = info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                        uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)curS2 * seqStride +
                                          (uint64_t)info.n2Idx * headStride + kL1 * D_SPLIT_SIZE;
                        DataCopy(bL1Tensor, oriKvGm[offset], nd2nzPara);
                    }
                    if (cmpSizeCur > 0) {
                        nd2nzPara.nValue = cmpSizeCur;
                        uint64_t batchStride = (constInfo.cmpKvStride0 == 0) ?
                                                   static_cast<uint64_t>(constInfo.cmpSeqSize) * seqStride :
                                                   constInfo.cmpKvStride0;
                        uint32_t cmpMixsizeCur = N_SPLIT_SIZE - info.actualSingleProcessSInnerOriSize % N_SPLIT_SIZE;
                        uint32_t oriOnlyLoopTimes = info.actualSingleProcessSInnerOriSize / N_SPLIT_SIZE;
                        uint32_t cmpLoopTimes = nL1 - oriOnlyLoopTimes;
                        uint64_t curS2 = (cmpLoopTimes == 0) ? 0 : (cmpMixsizeCur + (cmpLoopTimes - 1) * N_SPLIT_SIZE);
                        uint64_t offset = (uint64_t)info.bIdx * batchStride + curS2 * seqStride +
                                          (uint64_t)info.n2Idx * headStride + kL1 * D_SPLIT_SIZE;
                        DataCopy(bL1Tensor[oriSizeCur * 16], cmpKvGm[offset], nd2nzPara);
                    }
                } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
                    Nd2NzParams nd2nzPara;
                    nd2nzPara.ndNum = 1;
                    nd2nzPara.nValue = nL1Size;
                    nd2nzPara.dValue = constInfo.headDim >> 1;
                    nd2nzPara.srcDValue = constInfo.headDim;
                    nd2nzPara.dstNzC0Stride = nL1SizeAlign;
                    nd2nzPara.dstNzNStride = 1;
                    nd2nzPara.srcNdMatrixStride = 0;
                    nd2nzPara.dstNzMatrixStride = 0;

                    if (oriSizeCur > 0) {
                        nd2nzPara.nValue = oriSizeCur;
                        uint64_t curS2Offset = info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                        DataCopy(bL1Tensor,
                                 oriKvGm[info.tensorBOffset + curS2Offset * constInfo.headDim + kL1 * D_SPLIT_SIZE],
                                 nd2nzPara);
                    }
                    if (cmpSizeCur > 0) {
                        nd2nzPara.nValue = cmpSizeCur;
                        uint32_t cmpMixsizeCur = N_SPLIT_SIZE - info.actualSingleProcessSInnerOriSize % N_SPLIT_SIZE;
                        uint32_t oriOnlyLoopTimes = info.actualSingleProcessSInnerOriSize / N_SPLIT_SIZE;
                        uint32_t cmpLoopTimes = nL1 - oriOnlyLoopTimes;
                        uint64_t curS2Offset =
                            (cmpLoopTimes == 0) ?
                                0 :
                                (cmpMixsizeCur + static_cast<uint64_t>(cmpLoopTimes - 1) * N_SPLIT_SIZE);
                        DataCopy(bL1Tensor[oriSizeCur * 16],
                                 cmpKvGm[info.tensorCmpBOffset + curS2Offset * constInfo.headDim + kL1 * D_SPLIT_SIZE],
                                 nd2nzPara);
                    }
                }
            } else {
                if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
                    uint64_t curS2Offset = static_cast<uint64_t>(info.relativeS2Idx) * constInfo.s2BaseSize +
                                           info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                    while (copyFinishRowCnt < nL1Size) {
                        // 由于ori_left的存在， 即使第一块搬运也可能并非是pa_block的零点位
                        copyRowCnt = constInfo.paCmpBlockSize - curS2Offset % constInfo.paCmpBlockSize;
                        if (copyFinishRowCnt + copyRowCnt > nL1Size) {
                            copyRowCnt = nL1Size - copyFinishRowCnt;
                        }

                        Position startPos;
                        startPos.bIdx = info.bIdx;
                        startPos.n2Idx = info.n2Idx;
                        startPos.s2Idx = curS2Offset;
                        // 256、32等待7buf命名更改
                        startPos.dIdx = kL1 * 256; // mm1 右矩阵 bn2s2d, d为k轴不切; mm2 右矩阵, s2为k轴, d轴切分

                        PAShape shape;
                        shape.blockSize = constInfo.paCmpBlockSize;
                        shape.headNum = constInfo.kvHeadNum;
                        shape.headDim = constInfo.headDim;
                        shape.kvStride = constInfo.cmpKvStride0;
                        shape.actHeadDim = 256;
                        shape.maxblockNumPerBatch = constInfo.cmpMaxBlockNumPerBatch;
                        shape.copyRowNum = copyRowCnt;
                        shape.copyRowNumAlign = nL1SizeAlign;
                        kTensor = bL1Tensor[copyFinishRowCnt * 16];
                        DataCopyPA<KV_T>(kTensor, cmpKvGm, cmpBlockTableGm, shape, startPos);
                        // 更新循环变量
                        copyFinishRowCnt += copyRowCnt;
                        curS2Offset += copyRowCnt;
                    }
                } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
                    Nd2NzParams nd2nzPara;
                    nd2nzPara.ndNum = 1;
                    nd2nzPara.nValue = nL1Size;      // 行数
                    nd2nzPara.dValue = D_SPLIT_SIZE; // 256
                    nd2nzPara.srcDValue = constInfo.headDim;
                    nd2nzPara.dstNzC0Stride = nL1SizeAlign;
                    nd2nzPara.dstNzNStride = 1;
                    nd2nzPara.srcNdMatrixStride = 0;
                    nd2nzPara.dstNzMatrixStride = 0;

                    uint32_t headStride = constInfo.headDim;
                    uint32_t seqStride = constInfo.kvHeadNum * constInfo.headDim;
                    uint64_t batchStride = (constInfo.cmpKvStride0 == 0) ?
                                               static_cast<uint64_t>(constInfo.cmpSeqSize) * seqStride :
                                               constInfo.cmpKvStride0;

                    uint64_t curS2 = static_cast<uint64_t>(info.relativeS2Idx) * constInfo.s2BaseSize +
                                     info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                    uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)curS2 * seqStride +
                                      (uint64_t)info.n2Idx * headStride + kL1 * D_SPLIT_SIZE;
                    DataCopy(bL1Tensor, cmpKvGm[offset], nd2nzPara);
                } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
                    uint64_t curS2Offset = static_cast<uint64_t>(info.relativeS2Idx) * constInfo.s2BaseSize +
                                           info.s2StartPoint + nL1 * N_SPLIT_SIZE;
                    Nd2NzParams nd2nzPara;
                    nd2nzPara.ndNum = 1;
                    nd2nzPara.nValue = nL1Size;
                    nd2nzPara.dValue = constInfo.headDim >> 1;
                    nd2nzPara.srcDValue = constInfo.headDim;
                    nd2nzPara.dstNzC0Stride = nL1SizeAlign;
                    nd2nzPara.dstNzNStride = 1;
                    nd2nzPara.srcNdMatrixStride = 0;
                    nd2nzPara.dstNzMatrixStride = 0;
                    DataCopy(bL1Tensor,
                             cmpKvGm[info.tensorCmpBOffset + curS2Offset * constInfo.headDim + +kL1 * D_SPLIT_SIZE],
                             nd2nzPara);
                }
            }

            SetFlag<HardEvent::MTE2_MTE1>(mte21KVIds[kb]);
            WaitFlag<HardEvent::MTE2_MTE1>(mte21KVIds[kb]);
            mL1Size = M_SPLIT_SIZE;
            mL1SizeAlign = SMLAAlign(M_SPLIT_SIZE, 16U);
            for (uint32_t mL1 = 0; mL1 < mL1Loops; mL1++) {
                uint32_t aL1PaddingSize = 0; // 用于使左矩阵对齐到尾部, 以保证两块32K内存连续
                if (mL1 == (mL1Loops - 1)) {
                    mL1Size = mSize - (mL1Loops - 1) * M_SPLIT_SIZE;
                    mL1SizeAlign = SMLAAlign(mL1Size, 16U);
                    aL1PaddingSize = (M_SPLIT_SIZE - mL1SizeAlign) * 256;
                }
                uint32_t mIdx = qpL1BufIter + mL1;
                ka = GetQPL1RealIdx(mIdx, kL1);
                LocalTensor<Q_T> aL1Tensor = l1QPTensor[ka * L1_BLOCK_OFFSET + (1 - kL1) * aL1PaddingSize];
                if (nL1 == 0) {
                    if (kL1 == 0) {
                        WaitFlag<HardEvent::MTE1_MTE2>(mte21QPIds[ka]);
                        WaitFlag<HardEvent::MTE1_MTE2>(mte21QPIds[ka + 1]);
                        CopyInMm1AToL1(aL1Tensor, info, mSplitInfo.nBufferStartM + mL1 * M_SPLIT_SIZE, mL1Size, 256, 0);
                    } else {
                        LocalTensor<Q_T> qTmpTensor = aL1Tensor;
                        CopyInMm1AToL1(qTmpTensor, info, mSplitInfo.nBufferStartM + mL1 * M_SPLIT_SIZE, mL1Size, 256,
                                       256);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(mte21QPIds[ka]);
                    WaitFlag<HardEvent::MTE2_MTE1>(mte21QPIds[ka]);
                }
                // 使用unitflag同步
                LocalTensor cL0Tensor =
                    cL0TensorPingPong[(cL0BufIter % 2) *
                                      (L0C_PP_SIZE / sizeof(MM_OUT_T))]; // 需要保证cL0BufIter和m步调一致
                for (uint32_t kL0 = 0; kL0 < kL0Loops; kL0++) {
                    WaitFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                    LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(abL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
                    LoadDataMm1A(aL0Tensor, aL1Tensor, kL0, kL0Size, mL1SizeAlign, kL0Size);
                    LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(abL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
                    if (mL1 == 0) {
                        LoadDataMm1B(bL0Tensor, bL1Tensor, kL0, kL0Size, kL0Size, nL1SizeAlign);
                    }
                    SetFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));
                    WaitFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));

                    MmadParams mmadParams;
                    mmadParams.m = mL1SizeAlign;
                    mmadParams.n = nL1SizeAlign;
                    mmadParams.k = kL0Size;
                    mmadParams.cmatrixInitVal = (kL1 == 0 && kL0 == 0);
                    mmadParams.cmatrixSource = false;
                    mmadParams.unitFlag =
                        (kL1 == 1 && kL0 == (kL0Loops - 1)) ? 0b11 : 0b10; // 累加最后一次翻转flag, 表示可以搬出
                    Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                    if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                    abL0BufIter++;
                }

                if (nL1 == (nL1Loops - 1)) {
                    SetFlag<HardEvent::MTE1_MTE2>(mte21QPIds[ka]); // 反向同步, 表示L1中的A已经被mte1消费完
                }

                if (kL1 == 1) { // 最后一轮kL1循环
                    FixpipeParamsV220 fixParams;
                    fixParams.nSize = nL1SizeAlign;
                    fixParams.mSize = mL1SizeAlign;
                    fixParams.srcStride = mL1SizeAlign;
                    // 改成nSizeAlign
                    fixParams.dstStride = info.actualSingleProcessSInnerSizeAlign; // mm1ResGm两行之间的间隔
                    fixParams.unitFlag = 0b11;
                    fixParams.ndNum = 1; // 输出ND

                    Fixpipe(mm1ResGm[(info.loop % (constInfo.preLoadNum)) * constInfo.mmResUbSize + nL1 * N_SPLIT_SIZE +
                                     (mSplitInfo.nBufferStartM + mL1 * M_SPLIT_SIZE) *
                                         info.actualSingleProcessSInnerSizeAlign],
                            cL0Tensor, fixParams);
                }
                if (mL1Loops == 2) {
                    cL0BufIter++;
                }
            }

            SetFlag<HardEvent::MTE1_MTE2>(mte21KVIds[kb]); // 反向同步, 表示L1已经被mte1消费完
        }
        if (mL1Loops == 1) {
            cL0BufIter++;
        }
    }
    qpL1BufIter += mL1Loops;
}

template <typename SMLAT>
__aicore__ inline void SWACubeBlock<SMLAT>::ComputeMm2(const RunInfo &info, const MSplitInfo mSplitInfo)
{
    uint32_t mSize = mSplitInfo.nBufferDealM;
    uint32_t mSizeAlign = (mSize + 16 - 1) / 16;
    uint32_t mL1Loops = (mSize + M_SPLIT_SIZE - 1) / M_SPLIT_SIZE;
    uint32_t mL1SizeAlign = M_SPLIT_SIZE; // 16对齐
    uint32_t mL1Size = M_SPLIT_SIZE;      // m的实际大小

    uint32_t nSize = BlockAlign<KV_T>(constInfo.headDim);
    uint32_t nL1Loops = (nSize + N_SPLIT_SIZE - 1) / N_SPLIT_SIZE;
    uint32_t nL1SizeAlign = N_SPLIT_SIZE; // 16对齐
    uint32_t nL1Size = N_SPLIT_SIZE;      // n的实际大小

    uint32_t kSize = info.actualSingleProcessSInnerSize;
    uint32_t kL1Size = K_L1_SPLIT_SIZE;
    uint32_t kL1SizeAlign = SMLAAlign(kL1Size, 16U);
    uint32_t kL1Loops = (kSize + kL1Size - 1) / kL1Size;
    uint32_t kL0Size = K_L0_SPLIT_SIZE;
    uint32_t kL0Loops = (kL1Size + kL0Size - 1) / kL0Size;
    uint32_t kL0SizeAlign = kL0Size;
    LocalTensor<KV_T> bL1Tensor;
    LocalTensor<KV_T> subvTensor;
    // ka表示左矩阵4buf选择哪一块buf, kb表示右矩阵4buf选择哪一块buf
    uint32_t ka = 0, kb = 0;
    uint32_t mBaseIdx = qpL1BufIter;

    uint32_t swaSlot = info.loop & 1U;
    if (swaL1InUse_[swaSlot] && info.isOriOnly && !info.isOriCmpMix && mL1Loops == 1U &&
        constInfo.headDim == 512U && info.loop == swaL1Loop_[swaSlot] && kSize == swaL1NSize_[swaSlot]) {
        uint32_t mL1Size = mSize;
        uint32_t mL1SizeAlign = SMLAAlign(mL1Size, 16U);
        uint32_t kL0SzAlign = SMLAAlign(kSize, 16U);
        LocalTensor<KV_T> pL1 = l1QPTensor[0];
        LocalTensor<KV_T> kvCacheSlot = l1KVTensor[(swaSlot * 2U) * L1_BLOCK_OFFSET];

        WaitFlag<HardEvent::MTE1_MTE2>(mte21QPIds[0]);
        CopyInMm2AToL1(pL1, info, mSplitInfo.nBufferStartM, mL1Size, kSize, 0U);
        SetFlag<HardEvent::MTE2_MTE1>(mte21QPIds[0]);
        EnsureFmatrixLeft(mL1SizeAlign);

        WaitFlag<HardEvent::MTE2_MTE1>(mte21QPIds[0]);
        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT);
        LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[0];
        for (uint32_t nL1 = 0U; nL1 < 4U; ++nL1) {
            LocalTensor cL0Tensor = cL0TensorPingPong[(cL0BufIter & 1U) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];
            WaitFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter & 1U));
            LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(abL0BufIter & 1U) * (L0B_PP_SIZE / sizeof(KV_T))];
            LocalTensor<KV_T> bL1Src = kvCacheSlot[nL1 * kL0SzAlign * 128U];
            LoadBTransFast(bL0Tensor, bL1Src, kL0SzAlign, 128U);
            if (nL1 == 0U) {
                LoadA3DFast(aL0Tensor, pL1, mL1SizeAlign, kL0SzAlign);
                SetFlag<HardEvent::MTE1_MTE2>(mte21QPIds[0]);
            }
            SetFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter & 1U));
            WaitFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter & 1U));

            MmadParams mmadParams;
            mmadParams.m = mL1SizeAlign;
            mmadParams.n = 128U;
            mmadParams.k = kSize;
            mmadParams.cmatrixInitVal = true;
            mmadParams.cmatrixSource = false;
            mmadParams.unitFlag = 0b11;
            Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
            if ((mmadParams.m / 16U) * (mmadParams.n / 16U) < 10U) PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter & 1U));
            abL0BufIter++;

            FixpipeParamsV220 fixParams;
            fixParams.nSize = 128U;
            fixParams.mSize = mL1SizeAlign;
            fixParams.srcStride = mL1SizeAlign;
            fixParams.dstStride = nSize;
            fixParams.ndNum = 1;
            fixParams.unitFlag = 0b11;
            Fixpipe(mm2ResGm[(info.loop % (constInfo.preLoadNum)) * constInfo.bmm2ResUbSize +
                             static_cast<uint64_t>(mSplitInfo.nBufferStartM) * nSize + nL1 * N_SPLIT_SIZE],
                    cL0Tensor, fixParams);
            cL0BufIter++;
        }
        SetFlag<HardEvent::M_MTE1>(L0A_EVENT);
        l0aDirty_ = true;
        SetFlag<HardEvent::MTE1_MTE2>(mte21KVIds[swaSlot * 2U]);
        SetFlag<HardEvent::MTE1_MTE2>(mte21KVIds[swaSlot * 2U + 1U]);
        swaL1InUse_[swaSlot] = false;
        return;
    }

    ReleaseAllSwaL1Cache();
    DrainL0AForFallback();
    for (uint32_t nL1 = 0; nL1 < nL1Loops; nL1++) { // n切L1
        if (nL1 == (nL1Loops - 1)) {
            // 尾块
            nL1Size = nSize - (nL1Loops - 1) * N_SPLIT_SIZE;
            nL1SizeAlign = SMLAAlign(nL1Size, 16U);
        }
        // k l1写成一个循环, 和mm1保持一致
        kL1Size = K_L1_SPLIT_SIZE;
        kL1SizeAlign = SMLAAlign(kL1Size, 16U);
        uint32_t copyRowCnt = 0;
        for (uint32_t k1 = 0; k1 < kL1Loops; k1++) { // k切L1, 这里套了一层l0来操作
            if (k1 == (kL1Loops - 1)) {
                // 尾块
                kL1Size = kSize - (kL1Loops - 1) * K_L1_SPLIT_SIZE;
                kL1SizeAlign = SMLAAlign(kL1Size, 16U);
            }
            kvL1BufIter++;
            uint32_t kb = kvL1BufIter & 3U;
            WaitFlag<HardEvent::MTE1_MTE2>(mte21KVIds[kb]);
            bL1Tensor = l1KVTensor[kb * L1_BLOCK_OFFSET];
            uint32_t kOffset = k1 * kL0Loops;
            kL0Size = K_L0_SPLIT_SIZE;
            // 此处必须先初始化kL0Size, 再求kL0Loops, 否则由于循环会改变kL0Size大小, 导致kL0Loops错误
            kL0Loops = (kL1Size + kL0Size - 1) / kL0Size;
            kL0SizeAlign = kL0Size;
            for (uint32_t kL1 = kOffset; kL1 < kL0Loops + kOffset; kL1++) { // 128 循环搬pa
                if (kL1 == kOffset + kL0Loops - 1) {
                    // 尾块
                    kL0Size = kL1Size - (kL0Loops - 1) * kL0Size;
                    kL0SizeAlign = SMLAAlign(kL0Size, 16U);
                }

                uint32_t copyFinishRowCnt = 0;
                if (info.isOriOnly) {
                    if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
                        uint64_t curS2Offset = static_cast<uint64_t>(info.s2Idx) * constInfo.s2BaseSize +
                                               info.s2StartPoint + kL1 * K_L0_SPLIT_SIZE;
                        if (constInfo.hasOriSparseIndices) {
                            uint64_t mergeBase = static_cast<uint64_t>(info.cmpLoop % MERGE_CACHE_GM_BUF_NUM) *
                                                 N_WORKSPACE_SIZE * constInfo.headDim;
                            uint64_t mergeOffset =
                                mergeBase + static_cast<uint64_t>(kL1 * K_L0_SPLIT_SIZE) * constInfo.headDim +
                                nL1 * N_SPLIT_SIZE;
                            subvTensor = bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE];
                            GlobalTensor<KV_T> mergeSrcGm = kvMergeGm_[mergeOffset];
                            DataCopyGmNDToL1<KV_T>(subvTensor, mergeSrcGm, kL0Size, kL0SizeAlign, nL1Size,
                                                   constInfo.headDim);
                        } else
                            {
                                subvTensor = bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE];
                                CopyOriPAToL1Fast(subvTensor, info.bIdx, info.n2Idx, curS2Offset, kL0Size, kL0SizeAlign,
                                                  nL1 * N_SPLIT_SIZE, nL1Size);
                            }
                    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
                        subvTensor = bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE];
                        Nd2NzParams nd2nzPara;
                        nd2nzPara.ndNum = 1;
                        nd2nzPara.nValue = kL0Size; // 行数
                        nd2nzPara.dValue = nL1Size; // 256
                        nd2nzPara.srcDValue = constInfo.headDim;
                        nd2nzPara.dstNzC0Stride = kL0SizeAlign;
                        nd2nzPara.dstNzNStride = 1;
                        nd2nzPara.srcNdMatrixStride = 0;
                        nd2nzPara.dstNzMatrixStride = 0;

                        uint32_t headStride = constInfo.headDim;
                        uint32_t seqStride = constInfo.kvHeadNum * constInfo.headDim;
                        uint64_t batchStride = (constInfo.oriKvStride0 == 0) ?
                                                   static_cast<uint64_t>(constInfo.kvSeqSize) * seqStride :
                                                   constInfo.oriKvStride0;

                        uint64_t curS2 = info.s2StartPoint + kL1 * K_L0_SPLIT_SIZE;
                        uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)curS2 * seqStride +
                                          (uint64_t)info.n2Idx * headStride + nL1 * N_SPLIT_SIZE;
                        DataCopy(subvTensor, oriKvGm[offset], nd2nzPara);
                    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
                        uint64_t curS2Offset = static_cast<uint64_t>(info.s2Idx) * constInfo.s2BaseSize +
                                               info.s2StartPoint + kL1 * K_L0_SPLIT_SIZE;
                        Nd2NzParams nd2nzPara;
                        nd2nzPara.ndNum = 1;
                        nd2nzPara.nValue = kL0Size;      // 行数
                        nd2nzPara.dValue = N_SPLIT_SIZE; // constInfo.headDim;
                        nd2nzPara.srcDValue = constInfo.headDim;
                        nd2nzPara.dstNzC0Stride = kL0SizeAlign;
                        nd2nzPara.dstNzNStride = 1;
                        nd2nzPara.srcNdMatrixStride = 0;
                        nd2nzPara.dstNzMatrixStride = 0;
                        DataCopy(bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE],
                                 oriKvGm[info.tensorBOffset + curS2Offset * constInfo.headDim + nL1 * N_SPLIT_SIZE],
                                 nd2nzPara);
                    }
                } else if (info.isOriCmpMix) {
                    uint32_t cumKl0LoopSize = kL1 * K_L0_SPLIT_SIZE;
                    uint32_t oriSizeCur = (info.actualSingleProcessSInnerOriSize < cumKl0LoopSize) ?
                                              0 :
                                              (info.actualSingleProcessSInnerOriSize - cumKl0LoopSize);
                    oriSizeCur = (oriSizeCur > kL0Size) ? kL0Size : oriSizeCur;
                    uint32_t cmpSizeCur = kL0Size - oriSizeCur;
                    cmpSizeCur = (cmpSizeCur < info.actualSingleProcessSInnerCmpSize) ?
                                     cmpSizeCur :
                                     info.actualSingleProcessSInnerCmpSize;
                    if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
                        if (oriSizeCur > 0) {
                            copyFinishRowCnt = 0;
                            uint64_t curS2Offset = info.s2StartPoint + kL1 * K_L0_SPLIT_SIZE;
                            while (copyFinishRowCnt < oriSizeCur) {
                                copyRowCnt = constInfo.paOriBlockSize - curS2Offset % constInfo.paOriBlockSize;
                                if (copyFinishRowCnt + copyRowCnt > oriSizeCur) {
                                    copyRowCnt = oriSizeCur - copyFinishRowCnt;
                                }
                                Position startPos;
                                startPos.bIdx = info.bIdx;
                                startPos.n2Idx = info.n2Idx;
                                startPos.s2Idx = curS2Offset;
                                startPos.dIdx =
                                    nL1 * N_SPLIT_SIZE; // mm1 右矩阵 bn2s2d, d为k轴不切; mm2 右矩阵, s2为k轴, d轴切分
                                PAShape shape;
                                shape.blockSize = constInfo.paOriBlockSize;
                                shape.headNum = constInfo.kvHeadNum;
                                shape.headDim = constInfo.headDim;
                                shape.kvStride = constInfo.oriKvStride0;
                                shape.actHeadDim = nL1Size;
                                shape.maxblockNumPerBatch = constInfo.oriMaxBlockNumPerBatch;
                                shape.copyRowNum = copyRowCnt;
                                shape.copyRowNumAlign = kL0SizeAlign;
                                subvTensor =
                                    bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE + copyFinishRowCnt * 16];
                                DataCopyPA<KV_T>(subvTensor, oriKvGm, oriBlockTableGm, shape, startPos);

                                // 更新循环变量
                                copyFinishRowCnt += copyRowCnt;
                                curS2Offset += copyRowCnt;
                            }
                        }
                        if (cmpSizeCur > 0) {
                            copyFinishRowCnt = 0;
                            uint32_t cmpMixsizeCur =
                                K_L0_SPLIT_SIZE - info.actualSingleProcessSInnerOriSize % K_L0_SPLIT_SIZE;
                            uint32_t oriOnlyLoopTimes = info.actualSingleProcessSInnerOriSize / K_L0_SPLIT_SIZE;
                            uint32_t cmpLoopTimes = kL1 - oriOnlyLoopTimes;
                            uint64_t curS2Offset =
                                (cmpLoopTimes == 0) ?
                                    0 :
                                    (cmpMixsizeCur + static_cast<uint64_t>(cmpLoopTimes - 1) * K_L0_SPLIT_SIZE);
                            while (copyFinishRowCnt < cmpSizeCur) {
                                copyRowCnt = constInfo.paCmpBlockSize - curS2Offset % constInfo.paCmpBlockSize;
                                if (copyFinishRowCnt + copyRowCnt > cmpSizeCur) {
                                    copyRowCnt = cmpSizeCur - copyFinishRowCnt;
                                }

                                Position startPos;
                                startPos.bIdx = info.bIdx;
                                startPos.n2Idx = info.n2Idx;
                                startPos.s2Idx = curS2Offset;
                                // 256、32等待7buf命名更改
                                startPos.dIdx =
                                    nL1 * N_SPLIT_SIZE; // mm1 右矩阵 bn2s2d, d为k轴不切; mm2 右矩阵, s2为k轴, d轴切分

                                PAShape shape;
                                shape.blockSize = constInfo.paCmpBlockSize;
                                shape.headNum = constInfo.kvHeadNum;
                                shape.headDim = constInfo.headDim;
                                shape.kvStride = constInfo.cmpKvStride0;
                                shape.actHeadDim = nL1Size;
                                shape.maxblockNumPerBatch = constInfo.cmpMaxBlockNumPerBatch;
                                shape.copyRowNum = copyRowCnt;
                                shape.copyRowNumAlign = kL0SizeAlign;
                                subvTensor = bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE +
                                                       oriSizeCur * 16 + copyFinishRowCnt * 16];
                                DataCopyPA<KV_T>(subvTensor, cmpKvGm, cmpBlockTableGm, shape, startPos);
                                // 更新循环变量
                                copyFinishRowCnt += copyRowCnt;
                                curS2Offset += copyRowCnt;
                            }
                        }
                    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
                        Nd2NzParams nd2nzPara;
                        nd2nzPara.ndNum = 1;
                        nd2nzPara.nValue = kL0Size; // 行数
                        nd2nzPara.dValue = nL1Size; // 256
                        nd2nzPara.srcDValue = constInfo.headDim;
                        nd2nzPara.dstNzC0Stride = kL0SizeAlign;
                        nd2nzPara.dstNzNStride = 1;
                        nd2nzPara.srcNdMatrixStride = 0;
                        nd2nzPara.dstNzMatrixStride = 0;

                        uint32_t headStride = constInfo.headDim;
                        uint32_t seqStride = constInfo.kvHeadNum * constInfo.headDim;
                        if (oriSizeCur > 0) {
                            subvTensor = bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE];
                            nd2nzPara.nValue = oriSizeCur;
                            uint64_t batchStride = (constInfo.oriKvStride0 == 0) ?
                                                       static_cast<uint64_t>(constInfo.kvSeqSize) * seqStride :
                                                       constInfo.oriKvStride0;
                            uint64_t curS2 = info.s2StartPoint + kL1 * K_L0_SPLIT_SIZE;
                            uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)curS2 * seqStride +
                                              (uint64_t)info.n2Idx * headStride + nL1 * N_SPLIT_SIZE;
                            DataCopy(subvTensor, oriKvGm[offset], nd2nzPara);
                        }
                        if (cmpSizeCur > 0) {
                            nd2nzPara.nValue = cmpSizeCur;
                            subvTensor = bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE + oriSizeCur * 16];
                            uint64_t batchStride = (constInfo.cmpKvStride0 == 0) ?
                                                       static_cast<uint64_t>(constInfo.cmpSeqSize) * seqStride :
                                                       constInfo.cmpKvStride0;
                            uint32_t cmpMixsizeCur =
                                K_L0_SPLIT_SIZE - info.actualSingleProcessSInnerOriSize % K_L0_SPLIT_SIZE;
                            uint32_t oriOnlyLoopTimes = info.actualSingleProcessSInnerOriSize / K_L0_SPLIT_SIZE;
                            uint32_t cmpLoopTimes = kL1 - oriOnlyLoopTimes;
                            uint64_t curS2 =
                                (cmpLoopTimes == 0) ?
                                    0 :
                                    (cmpMixsizeCur + static_cast<uint64_t>(cmpLoopTimes - 1) * K_L0_SPLIT_SIZE);
                            uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)curS2 * seqStride +
                                              (uint64_t)info.n2Idx * headStride + nL1 * N_SPLIT_SIZE;
                            DataCopy(subvTensor, cmpKvGm[offset], nd2nzPara);
                        }
                    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
                        Nd2NzParams nd2nzPara;
                        nd2nzPara.ndNum = 1;
                        nd2nzPara.nValue = kL0Size;      // 行数
                        nd2nzPara.dValue = N_SPLIT_SIZE; // constInfo.headDim;
                        nd2nzPara.srcDValue = constInfo.headDim;
                        nd2nzPara.dstNzC0Stride = kL0SizeAlign;
                        nd2nzPara.dstNzNStride = 1;
                        nd2nzPara.srcNdMatrixStride = 0;
                        nd2nzPara.dstNzMatrixStride = 0;

                        if (oriSizeCur > 0) {
                            nd2nzPara.nValue = oriSizeCur;
                            uint64_t curS2Offset = info.s2StartPoint + kL1 * K_L0_SPLIT_SIZE;
                            DataCopy(bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE],
                                     oriKvGm[info.tensorBOffset + curS2Offset * constInfo.headDim + nL1 * N_SPLIT_SIZE],
                                     nd2nzPara);
                        }
                        if (cmpSizeCur > 0) {
                            nd2nzPara.nValue = cmpSizeCur;
                            uint32_t cmpMixsizeCur =
                                K_L0_SPLIT_SIZE - info.actualSingleProcessSInnerOriSize % K_L0_SPLIT_SIZE;
                            uint32_t oriOnlyLoopTimes = info.actualSingleProcessSInnerOriSize / K_L0_SPLIT_SIZE;
                            uint32_t cmpLoopTimes = kL1 - oriOnlyLoopTimes;
                            uint64_t curS2Offset =
                                (cmpLoopTimes == 0) ?
                                    0 :
                                    (cmpMixsizeCur + static_cast<uint64_t>(cmpLoopTimes - 1) * K_L0_SPLIT_SIZE);
                            DataCopy(
                                bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE + oriSizeCur * 16],
                                cmpKvGm[info.tensorCmpBOffset + curS2Offset * constInfo.headDim + nL1 * N_SPLIT_SIZE],
                                nd2nzPara);
                        }
                    }
                } else {
                    if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
                        uint64_t curS2Offset = static_cast<uint64_t>(info.relativeS2Idx) * constInfo.s2BaseSize +
                                               info.s2StartPoint + K_L0_SPLIT_SIZE * kL1;
                        while (copyFinishRowCnt < kL0Size) {
                            copyRowCnt = constInfo.paCmpBlockSize - curS2Offset % constInfo.paCmpBlockSize;
                            if (copyFinishRowCnt + copyRowCnt > kL0Size) {
                                copyRowCnt = kL0Size - copyFinishRowCnt;
                            }

                            Position startPos;
                            startPos.bIdx = info.bIdx;
                            startPos.n2Idx = info.n2Idx;
                            startPos.s2Idx = curS2Offset;
                            // 256、32等待7buf命名更改
                            startPos.dIdx =
                                nL1 * N_SPLIT_SIZE; // mm1 右矩阵 bn2s2d, d为k轴不切; mm2 右矩阵, s2为k轴, d轴切分

                            PAShape shape;
                            shape.blockSize = constInfo.paCmpBlockSize;
                            shape.headNum = constInfo.kvHeadNum;
                            shape.headDim = constInfo.headDim;
                            shape.kvStride = constInfo.cmpKvStride0;
                            shape.actHeadDim = nL1Size;
                            shape.maxblockNumPerBatch = constInfo.cmpMaxBlockNumPerBatch;
                            shape.copyRowNum = copyRowCnt;
                            shape.copyRowNumAlign = kL0SizeAlign;
                            subvTensor =
                                bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE + copyFinishRowCnt * 16];
                            DataCopyPA<KV_T>(subvTensor, cmpKvGm, cmpBlockTableGm, shape, startPos);
                            // 更新循环变量
                            copyFinishRowCnt += copyRowCnt;
                            curS2Offset += copyRowCnt;
                        }
                    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
                        subvTensor = bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE];
                        Nd2NzParams nd2nzPara;
                        nd2nzPara.ndNum = 1;
                        nd2nzPara.nValue = kL0Size; // 行数
                        nd2nzPara.dValue = nL1Size; // 256
                        nd2nzPara.srcDValue = constInfo.headDim;
                        nd2nzPara.dstNzC0Stride = kL0SizeAlign;
                        nd2nzPara.dstNzNStride = 1;
                        nd2nzPara.srcNdMatrixStride = 0;
                        nd2nzPara.dstNzMatrixStride = 0;

                        uint32_t headStride = constInfo.headDim;
                        uint32_t seqStride = constInfo.kvHeadNum * constInfo.headDim;
                        uint64_t batchStride = (constInfo.cmpKvStride0 == 0) ?
                                                   static_cast<uint64_t>(constInfo.cmpSeqSize) * seqStride :
                                                   constInfo.cmpKvStride0;

                        uint64_t curS2 = (uint64_t)info.relativeS2Idx * constInfo.s2BaseSize + info.s2StartPoint +
                                         K_L0_SPLIT_SIZE * kL1;
                        uint64_t offset = (uint64_t)info.bIdx * batchStride + (uint64_t)curS2 * seqStride +
                                          (uint64_t)info.n2Idx * headStride + nL1 * N_SPLIT_SIZE;
                        DataCopy(subvTensor, cmpKvGm[offset], nd2nzPara);
                    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
                        uint64_t curS2Offset = static_cast<uint64_t>(info.relativeS2Idx) * constInfo.s2BaseSize +
                                               info.s2StartPoint + K_L0_SPLIT_SIZE * kL1;
                        Nd2NzParams nd2nzPara;
                        nd2nzPara.ndNum = 1;
                        nd2nzPara.nValue = kL0Size;      // 行数
                        nd2nzPara.dValue = N_SPLIT_SIZE; // constInfo.headDim;
                        nd2nzPara.srcDValue = constInfo.headDim;
                        nd2nzPara.dstNzC0Stride = kL0SizeAlign;
                        nd2nzPara.dstNzNStride = 1;
                        nd2nzPara.srcNdMatrixStride = 0;
                        nd2nzPara.dstNzMatrixStride = 0;
                        DataCopy(bL1Tensor[(kL1 - kOffset) * K_L0_SPLIT_SIZE * N_SPLIT_SIZE],
                                 cmpKvGm[info.tensorCmpBOffset + curS2Offset * constInfo.headDim + nL1 * N_SPLIT_SIZE],
                                 nd2nzPara);
                    }
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(mte21KVIds[kb]);
            WaitFlag<HardEvent::MTE2_MTE1>(mte21KVIds[kb]);
            mL1SizeAlign = M_SPLIT_SIZE;
            mL1Size = M_SPLIT_SIZE; // m的实际大小
            for (uint32_t mL1 = 0; mL1 < mL1Loops; mL1++) {
                if (mL1 == (mL1Loops - 1)) {
                    // 尾块
                    mL1Size = mSize - (mL1Loops - 1) * M_SPLIT_SIZE;
                    mL1SizeAlign = SMLAAlign(mL1Size, 16U);
                }

                uint32_t mIdx = mBaseIdx + mL1;
                ka = GetQPL1RealIdx(mIdx, k1);
                LocalTensor<KV_T> aL1Tensor = l1QPTensor[ka * L1_BLOCK_OFFSET];
                if (nL1 == 0) {
                    WaitFlag<HardEvent::MTE1_MTE2>(mte21QPIds[ka]);
                    CopyInMm2AToL1(aL1Tensor, info, mSplitInfo.nBufferStartM + mL1 * M_SPLIT_SIZE, mL1Size, kL1Size,
                                   256 * k1);
                    SetFlag<HardEvent::MTE2_MTE1>(mte21QPIds[ka]);
                    WaitFlag<HardEvent::MTE2_MTE1>(mte21QPIds[ka]);
                }

                LocalTensor cL0Tensor =
                    cL0TensorPingPong[(cL0BufIter % 2) *
                                      (L0C_PP_SIZE / sizeof(MM_OUT_T))]; // 需要保证cL0BufIter和m步调一致
                uint32_t baseK = 128;
                uint32_t baseN = 128;
                kL0Size = 128;
                kL0SizeAlign = kL0Size;
                for (uint32_t kL0 = 0; kL0 < kL0Loops; kL0++) {
                    if (kL0 + 1 == kL0Loops) {
                        kL0Size = kL1Size - (kL0Loops - 1) * kL0Size;
                        kL0SizeAlign = SMLAAlign(kL0Size, 16U);
                    }
                    WaitFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                    LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(abL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
                    if (mL1 == 0 || kL0Loops != 2) {
                        LocalTensor<KV_T> bL1Src = bL1Tensor[kL0 * baseK * baseN];
                        LoadBTransFast(bL0Tensor, bL1Src, kL0SizeAlign, nL1SizeAlign);
                    }
                    LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(abL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
                    EnsureFmatrixLeft(mL1SizeAlign);
                    LocalTensor<KV_T> aL1Src = aL1Tensor[kL0 * baseK * mL1SizeAlign];
                    LoadA3DFast(aL0Tensor, aL1Src, mL1SizeAlign, kL0SizeAlign);
                    SetFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));
                    WaitFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));

                    MmadParams mmadParams;
                    mmadParams.m = mL1SizeAlign;
                    mmadParams.n = nL1SizeAlign;
                    mmadParams.k = kL0Size;
                    mmadParams.cmatrixInitVal = (kL0 == 0 && k1 == 0);
                    mmadParams.cmatrixSource = false;
                    mmadParams.unitFlag = ((k1 == (kL1Loops - 1)) && (kL0 == (kL0Loops - 1))) ? 0b11 : 0b10;

                    Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                    if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                    abL0BufIter++;
                }

                if (nL1 == (nL1Loops - 1)) { // nL1最后一轮, 需要将B驻留在L1中, 用于下一轮的计算？
                    SetFlag<HardEvent::MTE1_MTE2>(mte21QPIds[ka]); // 反向同步, 表示L1中的A已经被mte1消费完
                }

                if (k1 == (kL1Loops - 1)) {
                    // ND
                    FixpipeParamsV220 fixParams;
                    fixParams.nSize = nL1SizeAlign;
                    fixParams.mSize = mL1SizeAlign;
                    fixParams.srcStride = mL1SizeAlign;
                    fixParams.dstStride = nSize; // mm2ResGm两行之间的间隔
                    fixParams.ndNum = 1;         // 输出ND
                    fixParams.unitFlag = 0b11;

                    uint64_t mm2Offset = (mSplitInfo.nBufferStartM + mL1 * M_SPLIT_SIZE) * nSize + nL1 * N_SPLIT_SIZE;
                    Fixpipe(mm2ResGm[(info.loop % (constInfo.preLoadNum)) * constInfo.bmm2ResUbSize + mm2Offset],
                            cL0Tensor, fixParams);
                }

                if (mL1Loops == 2) {
                    cL0BufIter++;
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(mte21KVIds[kb]); // 反向同步, 表示L1已经被mte1消费完
        }
        // cL0BufIter已经不在使用
        if (mL1Loops == 1) {
            cL0BufIter++;
        }
    }
    qpL1BufIter += mL1Loops;
}
} // namespace SMLAKernel
#endif
