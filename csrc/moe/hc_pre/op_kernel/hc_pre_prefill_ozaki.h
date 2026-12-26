#ifndef HC_PRE_PREFILL_OZAKI_H
#define HC_PRE_PREFILL_OZAKI_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "hc_pre_base.h"

namespace HcPre {
using namespace AscendC;

constexpr uint16_t OZ_FLAG_AIV_ALL = 4;
constexpr uint16_t OZ_FLAG_AIV_TO_AIC = 5;
constexpr uint16_t OZ_FLAG_AIC_ALL = 6;
constexpr uint16_t OZ_FLAG_AIC_TO_AIV = 7;
constexpr uint64_t OZ_MM_OUT_STRIDE = 128; // 512B aligned row stride in wsMm (holds 48 floats)
constexpr uint64_t OZ_N_HILO = 48;         // 24 W_hi + 24 W_lo
constexpr uint64_t OZ_M_L1_CAP = 208;      // 208*512*2*2 (416KB) + 48*512*2*2 (96KB) = 512KB exact! Single M-tile up to bs=4160!

__aicore__ inline uint64_t OzCeilAlign64(uint64_t a, uint64_t b)
{
    return ((a + b - 1) / b) * b;
}

__aicore__ inline void OzPickGrid(int64_t bs, int64_t cubeCoreNum, int64_t &mDim, int64_t &kDim)
{
    if (bs >= 640 || cubeCoreNum != 20) {
        mDim = cubeCoreNum;
        kDim = 1;
    } else if (bs >= 256) {
        mDim = 10;
        kDim = 2;
    } else if (bs >= 128) {
        mDim = 4;
        kDim = 5;
    } else {
        mDim = 2;
        kDim = 10;
    }
}

__aicore__ inline void OzGetPartition(int64_t total, int64_t parts, int64_t idx,
                                      int64_t &start, int64_t &len)
{
    int64_t base = total / parts;
    int64_t rem = total % parts;
    start = idx * base + (idx < rem ? idx : rem);
    len = base + (idx < rem ? 1 : 0);
}

__aicore__ inline void OzGetAivPartition(int64_t bs, int64_t cubeCoreNum, int64_t aivIdx,
                                         int64_t &aivMStart, int64_t &aivMLen)
{
    int64_t mDim = 0, kDim = 0;
    OzPickGrid(bs, cubeCoreNum, mDim, kDim);
    if (kDim == 1) {
        int64_t aicIdx = aivIdx >> 1;
        int64_t sub = aivIdx & 1;
        int64_t aicMStart = 0, aicMLen = 0;
        OzGetPartition(bs, cubeCoreNum, aicIdx, aicMStart, aicMLen);
        int64_t half0 = (aicMLen + 1) >> 1;
        if (sub == 0) {
            aivMStart = aicMStart;
            aivMLen = half0;
        } else {
            aivMStart = aicMStart + half0;
            aivMLen = aicMLen - half0;
        }
    } else {
        OzGetPartition(bs, cubeCoreNum * 2, aivIdx, aivMStart, aivMLen);
    }
}

// ==================== Step 0: All 40 AIVs cast hc_fn[24, K] FP32 -> wsW_hilo[48, K] BF16 ====================
class HcPrePrefillStep0WCast {
public:
    __aicore__ inline void Process(GM_ADDR hcFn, GM_ADDR wsBase, const HcPreTilingData *tilingData, TPipe *pipe)
    {
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(OZ_FLAG_AIV_TO_AIC);
            return;
        }
        int64_t k = tilingData->k;
        int64_t aivCoreNum = tilingData->cubeCoreNum * 2;
        int64_t aivIdx = GetBlockIdx();

        int64_t totalKBlocks = k / 16;
        int64_t kbStart = 0, kbLen = 0;
        OzGetPartition(totalKBlocks, aivCoreNum, aivIdx, kbStart, kbLen);
        int64_t myKStart = kbStart * 16;
        int64_t myKLen = kbLen * 16;

        if (myKLen > 0) {
            GlobalTensor<float> hcFnGm;
            GlobalTensor<bfloat16_t> wsWGm;
            hcFnGm.SetGlobalBuffer((__gm__ float *)hcFn);
            wsWGm.SetGlobalBuffer((__gm__ bfloat16_t *)wsBase);

            constexpr int64_t R_STEP = 12;
            constexpr int64_t K_STEP_MAX = 512;

            TQue<QuePosition::VECIN, 2> wInQue;
            TQue<QuePosition::VECOUT, 2> wOutQue;
            TBuf<QuePosition::VECCALC> wHiF32Buf;
            pipe->InitBuffer(wInQue, 2, R_STEP * K_STEP_MAX * sizeof(float));
            pipe->InitBuffer(wOutQue, 2, (2 * R_STEP) * K_STEP_MAX * sizeof(bfloat16_t));
            pipe->InitBuffer(wHiF32Buf, R_STEP * K_STEP_MAX * sizeof(float));
            LocalTensor<float> wHiF32 = wHiF32Buf.Get<float>();

            for (int64_t kOff = 0; kOff < myKLen; kOff += K_STEP_MAX) {
                int64_t curK = (kOff + K_STEP_MAX <= myKLen) ? K_STEP_MAX : (myKLen - kOff);
                int64_t gK = myKStart + kOff;
                uint16_t inBlkLen = static_cast<uint16_t>(curK / 8);
                uint16_t inSrcStride = static_cast<uint16_t>((k - curK) / 8);
                uint16_t outBlkLen = static_cast<uint16_t>(curK / 16);
                uint16_t outDstStride = static_cast<uint16_t>((k - curK) / 16);

                {
                    LocalTensor<float> wIn0 = wInQue.AllocTensor<float>();
                    DataCopyParams inP0{R_STEP, inBlkLen, inSrcStride, 0};
                    DataCopy(wIn0, hcFnGm[gK], inP0);
                    wInQue.EnQue(wIn0);
                }
                for (int64_t rOff = 0; rOff < 24; rOff += R_STEP) {
                    if (rOff + R_STEP < 24) {
                        LocalTensor<float> wInN = wInQue.AllocTensor<float>();
                        DataCopyParams inPN{R_STEP, inBlkLen, inSrcStride, 0};
                        DataCopy(wInN, hcFnGm[(rOff + R_STEP) * k + gK], inPN);
                        wInQue.EnQue(wInN);
                    }
                    LocalTensor<float> wIn = wInQue.DeQue<float>();
                    LocalTensor<bfloat16_t> wOut = wOutQue.AllocTensor<bfloat16_t>();
                    LocalTensor<bfloat16_t> wHiBf = wOut[0];
                    LocalTensor<bfloat16_t> wLoBf = wOut[R_STEP * curK];

                    int32_t cnt = static_cast<int32_t>(R_STEP * curK);
                    Cast(wHiBf, wIn, RoundMode::CAST_RINT, cnt);
                    PipeBarrier<PIPE_V>();
                    Cast(wHiF32, wHiBf, RoundMode::CAST_NONE, cnt);
                    PipeBarrier<PIPE_V>();
                    Sub(wIn, wIn, wHiF32, cnt);
                    PipeBarrier<PIPE_V>();
                    Cast(wLoBf, wIn, RoundMode::CAST_RINT, cnt);
                    wInQue.FreeTensor(wIn);
                    wOutQue.EnQue(wOut);

                    wOut = wOutQue.DeQue<bfloat16_t>();
                    DataCopyParams outP{R_STEP, outBlkLen, 0, outDstStride};
                    DataCopy(wsWGm[rOff * k + gK], wOut[0], outP);
                    DataCopy(wsWGm[(24 + rOff) * k + gK], wOut[R_STEP * curK], outP);
                    wOutQue.FreeTensor(wOut);
                }
            }
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(OZ_FLAG_AIV_ALL);
        CrossCoreWaitFlag(OZ_FLAG_AIV_ALL);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(OZ_FLAG_AIV_TO_AIC);
    }
};

// ==================== Step 1: Concurrent AIC (512KB L1 Single-Tile BF16 Ozaki) || AIV (FMA y + sqSum) ====================
class HcPrePrefillStep1Concurrent {
public:
    __aicore__ inline void RunAic(GM_ADDR x, GM_ADDR wsBase, const HcPreTilingData *tilingData, TPipe *pipe)
    {
        int64_t bs = tilingData->bs;
        int64_t k = tilingData->k;
        int64_t aicIdx = GetBlockIdx();
        int64_t mDim = 0, kDim = 0;
        OzPickGrid(bs, tilingData->cubeCoreNum, mDim, kDim);

        int64_t mBlk = aicIdx / kDim;
        int64_t kBlk = aicIdx % kDim;
        int64_t aicMStart = 0, aicMLen = 0;
        OzGetPartition(bs, mDim, mBlk, aicMStart, aicMLen);

        int64_t kbStart = 0, kbLen = 0;
        OzGetPartition(k / 16, kDim, kBlk, kbStart, kbLen);
        uint64_t myKStart = static_cast<uint64_t>(kbStart * 16);
        uint64_t myKLen = static_cast<uint64_t>(kbLen * 16);

        if (aicMLen <= 0 || myKLen == 0) {
            if (kDim > 1) {
                CrossCoreSetFlag<0x0, PIPE_FIX>(OZ_FLAG_AIC_ALL);
                CrossCoreWaitFlag(OZ_FLAG_AIC_ALL);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(OZ_FLAG_AIC_TO_AIV);
            return;
        }

        uint64_t wsWBytes = OzCeilAlign64(static_cast<uint64_t>(OZ_N_HILO) * k * sizeof(bfloat16_t), 512);
        GlobalTensor<bfloat16_t> xGm;
        GlobalTensor<bfloat16_t> wsWGm;
        GlobalTensor<float> wsMmGm;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x);
        wsWGm.SetGlobalBuffer((__gm__ bfloat16_t *)wsBase);
        wsMmGm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWBytes));

        // Full 512KB L1: 416KB A1 (2 x 208*512 BF16) + 96KB B1 (2 x 48*512 BF16) = 512KB exact!
        constexpr uint64_t K_L1_MAX = 512;           // 1024 bytes = 2x512B aligned bursts!
        constexpr uint64_t L1A_SLOT_ELEMS = 106496;  // 208 * 512 = 208KB / 2B
        constexpr uint64_t L1B_SLOT_ELEMS = 24576;   // 48 * 512  = 48KB / 2B
        constexpr uint64_t L0AB_SLOT_ELEMS = 16384;  // 32KB / 2B
        constexpr uint64_t L0C_SLOT_ELEMS = 16384;   // 64KB / 4B

        TBuf<TPosition::A1> l1aBuf;
        TBuf<TPosition::B1> l1bBuf;
        TBuf<TPosition::A2> l0aBuf;
        TBuf<TPosition::B2> l0bBuf;
        TBuf<TPosition::CO1> l0cBuf;
        pipe->InitBuffer(l1aBuf, L1A_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l1bBuf, L1B_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l0aBuf, L0AB_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l0bBuf, L0AB_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l0cBuf, L0C_SLOT_ELEMS * 2 * sizeof(float));

        LocalTensor<bfloat16_t> l1a = l1aBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> l1b = l1bBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> l0a = l0aBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> l0b = l0bBuf.Get<bfloat16_t>();
        LocalTensor<float> l0c = l0cBuf.Get<float>();

        constexpr int32_t EV_BASE = 4; // Avoid TPipe's reserved 0..2 event IDs!
        SetFlag<HardEvent::MTE1_MTE2>(EV_BASE + 0);
        SetFlag<HardEvent::MTE1_MTE2>(EV_BASE + 1);
        SetFlag<HardEvent::M_MTE1>(EV_BASE + 0);
        SetFlag<HardEvent::M_MTE1>(EV_BASE + 1);
        SetFlag<HardEvent::FIX_M>(EV_BASE + 0);
        SetFlag<HardEvent::FIX_M>(EV_BASE + 1);

        uint64_t l1Step = 0;
        uint64_t l0Step = 0;
        uint64_t l0cStep = 0;
        uint64_t kOutBase = static_cast<uint64_t>(kBlk * bs) * OZ_MM_OUT_STRIDE;

        static constexpr IsResetLoad3dConfig LOAD3DV2_CFG = {true, true};
        uint64_t numKSteps = (myKLen + K_L1_MAX - 1) / K_L1_MAX;

        for (int64_t mLocal = 0; mLocal < aicMLen; mLocal += OZ_M_L1_CAP) {
            uint64_t curM = static_cast<uint64_t>(
                (mLocal + static_cast<int64_t>(OZ_M_L1_CAP) <= aicMLen) ? OZ_M_L1_CAP : (aicMLen - mLocal));
            uint64_t mAlign16 = OzCeilAlign64(curM, 16);
            uint64_t gM = static_cast<uint64_t>(aicMStart + mLocal);
            uint64_t kL0Max = (mAlign16 <= 128) ? 128ULL : 64ULL;

            uint64_t l0cSlot = l0cStep & 1;
            WaitFlag<HardEvent::FIX_M>(EV_BASE + l0cSlot);

            {
                uint64_t curKL1 = (K_L1_MAX <= myKLen) ? K_L1_MAX : myKLen;
                uint64_t s0 = l1Step & 1;
                WaitFlag<HardEvent::MTE1_MTE2>(EV_BASE + s0);
                Nd2NzParams aP;
                aP.ndNum = 1;
                aP.nValue = curM;
                aP.dValue = curKL1;
                aP.srcNdMatrixStride = 0;
                aP.srcDValue = static_cast<uint64_t>(k);
                aP.dstNzC0Stride = mAlign16;
                aP.dstNzNStride = 1;
                aP.dstNzMatrixStride = 0;
                DataCopy(l1a[s0 * L1A_SLOT_ELEMS], xGm[gM * static_cast<uint64_t>(k) + myKStart], aP);

                Nd2NzParams bP;
                bP.ndNum = 1;
                bP.nValue = OZ_N_HILO;
                bP.dValue = curKL1;
                bP.srcNdMatrixStride = 0;
                bP.srcDValue = static_cast<uint64_t>(k);
                bP.dstNzC0Stride = OZ_N_HILO;
                bP.dstNzNStride = 1;
                bP.dstNzMatrixStride = 0;
                DataCopy(l1b[s0 * L1B_SLOT_ELEMS], wsWGm[myKStart], bP);
                SetFlag<HardEvent::MTE2_MTE1>(EV_BASE + s0);
            }

            for (uint64_t kStep = 0; kStep < numKSteps; kStep++) {
                uint64_t kOff = kStep * K_L1_MAX;
                uint64_t curKL1 = (kOff + K_L1_MAX <= myKLen) ? K_L1_MAX : (myKLen - kOff);

                if (kStep + 1 < numKSteps) {
                    uint64_t nextKOff = (kStep + 1) * K_L1_MAX;
                    uint64_t nextKL1 = (nextKOff + K_L1_MAX <= myKLen) ? K_L1_MAX : (myKLen - nextKOff);
                    uint64_t ns = (l1Step + 1) & 1;
                    WaitFlag<HardEvent::MTE1_MTE2>(EV_BASE + ns);
                    Nd2NzParams aP;
                    aP.ndNum = 1;
                    aP.nValue = curM;
                    aP.dValue = nextKL1;
                    aP.srcNdMatrixStride = 0;
                    aP.srcDValue = static_cast<uint64_t>(k);
                    aP.dstNzC0Stride = mAlign16;
                    aP.dstNzNStride = 1;
                    aP.dstNzMatrixStride = 0;
                    DataCopy(l1a[ns * L1A_SLOT_ELEMS], xGm[gM * static_cast<uint64_t>(k) + myKStart + nextKOff], aP);

                    Nd2NzParams bP;
                    bP.ndNum = 1;
                    bP.nValue = OZ_N_HILO;
                    bP.dValue = nextKL1;
                    bP.srcNdMatrixStride = 0;
                    bP.srcDValue = static_cast<uint64_t>(k);
                    bP.dstNzC0Stride = OZ_N_HILO;
                    bP.dstNzNStride = 1;
                    bP.dstNzMatrixStride = 0;
                    DataCopy(l1b[ns * L1B_SLOT_ELEMS], wsWGm[myKStart + nextKOff], bP);
                    SetFlag<HardEvent::MTE2_MTE1>(EV_BASE + ns);
                }

                uint64_t cs = l1Step & 1;
                WaitFlag<HardEvent::MTE2_MTE1>(EV_BASE + cs);

                for (uint64_t kL0Off = 0; kL0Off < curKL1; kL0Off += kL0Max) {
                    uint64_t curKL0 = (kL0Off + kL0Max <= curKL1) ? kL0Max : (curKL1 - kL0Off);
                    uint64_t l0s = l0Step & 1;
                    WaitFlag<HardEvent::M_MTE1>(EV_BASE + l0s);

                    LoadData3DParamsV2<bfloat16_t> ldA;
                    ldA.l1H = mAlign16 / 16;
                    ldA.l1W = 16;
                    ldA.padList[0] = 0;
                    ldA.padList[1] = 0;
                    ldA.padList[2] = 0;
                    ldA.padList[3] = 255;
                    ldA.mExtension = mAlign16;
                    ldA.kExtension = curKL0;
                    ldA.mStartPt = 0;
                    ldA.kStartPt = 0;
                    ldA.strideW = 1;
                    ldA.strideH = 1;
                    ldA.filterW = 1;
                    ldA.filterSizeW = 0;
                    ldA.filterH = 1;
                    ldA.filterSizeH = 0;
                    ldA.dilationFilterW = 1;
                    ldA.dilationFilterH = 1;
                    ldA.enTranspose = 0;
                    ldA.fMatrixCtrl = 0;
                    ldA.channelSize = curKL0;
                    LoadData<bfloat16_t, LOAD3DV2_CFG>(
                        l0a[l0s * L0AB_SLOT_ELEMS],
                        l1a[cs * L1A_SLOT_ELEMS + mAlign16 * kL0Off],
                        ldA);

                    LoadData2DParams ldB;
                    ldB.startIndex = 0;
                    ldB.repeatTimes = static_cast<uint16_t>((OZ_N_HILO / 16) * (curKL0 / 16));
                    ldB.srcStride = 1;
                    ldB.dstGap = 0;
                    ldB.ifTranspose = false;
                    LoadData(
                        l0b[l0s * L0AB_SLOT_ELEMS],
                        l1b[cs * L1B_SLOT_ELEMS + OZ_N_HILO * kL0Off],
                        ldB);

                    SetFlag<HardEvent::MTE1_M>(EV_BASE + l0s);
                    WaitFlag<HardEvent::MTE1_M>(EV_BASE + l0s);

                    bool isFirst = (kStep == 0 && kL0Off == 0);
                    bool isLast = (kStep == numKSteps - 1 && kL0Off + curKL0 >= curKL1);
                    MmadParams mmP;
                    mmP.m = mAlign16;
                    mmP.n = OZ_N_HILO;
                    mmP.k = curKL0;
                    mmP.cmatrixInitVal = isFirst;
                    mmP.cmatrixSource = false;
                    mmP.unitFlag = isLast ? 0b11 : 0b10;
                    Mmad(l0c[l0cSlot * L0C_SLOT_ELEMS],
                         l0a[l0s * L0AB_SLOT_ELEMS],
                         l0b[l0s * L0AB_SLOT_ELEMS],
                         mmP);
                    if ((mAlign16 / 16) * (OZ_N_HILO / 16) < 10) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(EV_BASE + l0s);
                    l0Step++;
                }

                SetFlag<HardEvent::MTE1_MTE2>(EV_BASE + cs);
                l1Step++;
            }

            DataCopyCO12DstParams fixP;
            fixP.nSize = OZ_N_HILO;
            fixP.mSize = curM;
            fixP.quantPre = QuantMode_t::NoQuant;
            fixP.nz2ndEn = true;
            fixP.dstStride = OZ_MM_OUT_STRIDE;
            fixP.srcStride = mAlign16;
            fixP.unitFlag = 3;
            SetFixpipeNz2ndFlag(1, 1, 1);
            DataCopy(wsMmGm[kOutBase + gM * OZ_MM_OUT_STRIDE], l0c[l0cSlot * L0C_SLOT_ELEMS], fixP);
            SetFlag<HardEvent::FIX_M>(EV_BASE + l0cSlot);
            l0cStep++;
        }

        if (kDim > 1) {
            CrossCoreSetFlag<0x0, PIPE_FIX>(OZ_FLAG_AIC_ALL);
            CrossCoreWaitFlag(OZ_FLAG_AIC_ALL);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(OZ_FLAG_AIC_TO_AIV);

        WaitFlag<HardEvent::MTE1_MTE2>(EV_BASE + 0);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_BASE + 1);
        WaitFlag<HardEvent::M_MTE1>(EV_BASE + 0);
        WaitFlag<HardEvent::M_MTE1>(EV_BASE + 1);
        WaitFlag<HardEvent::FIX_M>(EV_BASE + 0);
        WaitFlag<HardEvent::FIX_M>(EV_BASE + 1);
    }

    __aicore__ inline void IssueLoadX(TQue<QuePosition::VECIN, 2> &xQue, const GlobalTensor<bfloat16_t> &xGm,
                                      int64_t gRow, int64_t tIdx, int64_t d, int64_t dTile, bool dAligned16)
    {
        int64_t dOff = tIdx * dTile;
        int64_t curD = (dOff + dTile <= d) ? dTile : (d - dOff);
        bool curAligned = dAligned16 && ((curD % 16) == 0);
        LocalTensor<bfloat16_t> xIn = xQue.AllocTensor<bfloat16_t>();
        if (curAligned) {
            DataCopyParams cp{4, static_cast<uint16_t>(curD / 16), static_cast<uint16_t>((d - curD) / 16), 0};
            DataCopy(xIn, xGm[gRow * 4 * d + dOff], cp);
        } else {
            DataCopyExtParams cp;
            cp.blockCount = 4;
            cp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
            cp.srcStride = static_cast<uint32_t>((d - curD) * sizeof(bfloat16_t));
            cp.dstStride = 0;
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
            DataCopyPad(xIn, xGm[gRow * 4 * d + dOff], cp, pad);
        }
        xQue.EnQue(xIn);
    }

    __aicore__ inline void RunAiv(GM_ADDR x, GM_ADDR preMix, GM_ADDR y, GM_ADDR wsBase,
                                  const HcPreTilingData *tilingData, TPipe *pipe)
    {
        int64_t bs = tilingData->bs;
        int64_t d = tilingData->d;
        int64_t k = tilingData->k;
        bool hasPreMix = (tilingData->hasPreMix != 0);
        int64_t aivIdx = GetBlockIdx();
        int64_t mDim = 0, kDim = 0;
        OzPickGrid(bs, tilingData->cubeCoreNum, mDim, kDim);

        int64_t aivMStart = 0, aivMLen = 0;
        OzGetAivPartition(bs, tilingData->cubeCoreNum, aivIdx, aivMStart, aivMLen);
        if (aivMLen <= 0) {
            return;
        }

        uint64_t wsWBytes = OzCeilAlign64(static_cast<uint64_t>(OZ_N_HILO) * k * sizeof(bfloat16_t), 512);
        uint64_t wsMmBytes = OzCeilAlign64(static_cast<uint64_t>(kDim * bs) * OZ_MM_OUT_STRIDE * sizeof(float), 512);

        GlobalTensor<bfloat16_t> xGm;
        GlobalTensor<float> preMixGm;
        GlobalTensor<bfloat16_t> yGm;
        GlobalTensor<float> wsSqSumGm;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x);
        preMixGm.SetGlobalBuffer((__gm__ float *)preMix);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y);
        wsSqSumGm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWBytes + wsMmBytes));

        int64_t dTile = 2560;
        if (d <= 2560) {
            dTile = d;
        } else if (d <= 5120) {
            dTile = CeilAlign(CeilDiv(static_cast<int32_t>(d), 2), 16);
        }
        int64_t dTileAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(dTile));
        int64_t dTiles = CeilDiv(static_cast<int32_t>(d), static_cast<int32_t>(dTile));
        bool dAligned16 = ((d % 16) == 0);
        int32_t firstD = static_cast<int32_t>((dTile <= d) ? dTile : d);
        int32_t firstDAlign64 = CeilAlign(firstD, 64);

        constexpr int64_t ROW_CHUNK = 128;
        TQue<QuePosition::VECIN, 2> xQue;
        TQue<QuePosition::VECOUT, 2> yQue;
        TBuf<QuePosition::VECCALC> xF32Buf;
        TBuf<QuePosition::VECCALC> yF32Buf;
        TBuf<QuePosition::VECCALC> sqAccBuf;
        TBuf<QuePosition::VECCALC> redWorkBuf;
        TBuf<QuePosition::VECCALC> sqRowBlocksBuf; // 128 rows * 8 floats = 4KB
        TBuf<QuePosition::VECCALC> sqOutBuf;
        TBuf<QuePosition::VECCALC> maskBit0Buf;
        TBuf<QuePosition::VECCALC> preMixBuf;

        pipe->InitBuffer(xQue, 2, 4 * dTileAlign * sizeof(bfloat16_t));
        pipe->InitBuffer(xF32Buf, 4 * dTileAlign * sizeof(float));
        pipe->InitBuffer(sqAccBuf, firstDAlign64 * sizeof(float));
        pipe->InitBuffer(redWorkBuf, 64 * sizeof(float));
        pipe->InitBuffer(sqRowBlocksBuf, ROW_CHUNK * 8 * sizeof(float));
        pipe->InitBuffer(sqOutBuf, ROW_CHUNK * sizeof(float));
        pipe->InitBuffer(maskBit0Buf, 8 * sizeof(uint32_t));
        if (hasPreMix) {
            pipe->InitBuffer(yQue, 2, dTileAlign * sizeof(bfloat16_t));
            pipe->InitBuffer(yF32Buf, dTileAlign * sizeof(float));
            pipe->InitBuffer(preMixBuf, ROW_CHUNK * 4 * sizeof(float));
        }

        LocalTensor<float> xF32 = xF32Buf.Get<float>();
        LocalTensor<float> sqAcc = sqAccBuf.Get<float>();
        LocalTensor<float> redWork = redWorkBuf.Get<float>();
        LocalTensor<float> sqRowBlocks = sqRowBlocksBuf.Get<float>();
        LocalTensor<float> sqOut = sqOutBuf.Get<float>();
        LocalTensor<uint32_t> maskBit0 = maskBit0Buf.Get<uint32_t>();
        LocalTensor<float> yF32;
        LocalTensor<float> preMixLocal;
        if (hasPreMix) {
            yF32 = yF32Buf.Get<float>();
            preMixLocal = preMixBuf.Get<float>();
        }

        if (firstD < firstDAlign64) {
            Duplicate(sqAcc, 0.0f, firstDAlign64);
        }
        Duplicate(maskBit0, static_cast<uint32_t>(1u), 8);
        PipeBarrier<PIPE_V>();

        event_t evVM3 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE3));
        event_t evM3V = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE3_V));
        event_t evM2S = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_S));
        event_t evSM2 = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_MTE2));

        for (int64_t chunkStart = 0; chunkStart < aivMLen; chunkStart += ROW_CHUNK) {
            int64_t chunkRows = (chunkStart + ROW_CHUNK <= aivMLen) ? ROW_CHUNK : (aivMLen - chunkStart);
            if (hasPreMix) {
                DataCopyExtParams pmP;
                pmP.blockCount = 1;
                pmP.blockLen = static_cast<uint32_t>(chunkRows * 4 * sizeof(float));
                pmP.srcStride = 0;
                pmP.dstStride = 0;
                DataCopyPadExtParams<float> pmPad{false, 0, 0, 0.0f};
                DataCopyPad(preMixLocal, preMixGm[(aivMStart + chunkStart) * 4], pmP, pmPad);
                SetFlag<HardEvent::MTE2_S>(evM2S);
                WaitFlag<HardEvent::MTE2_S>(evM2S);
            }

            int64_t totalTiles = chunkRows * dTiles;
            IssueLoadX(xQue, xGm, aivMStart + chunkStart, 0, d, dTile, dAligned16);

            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            for (int64_t ti = 0; ti < totalTiles; ti++) {
                if (ti + 1 < totalTiles) {
                    int64_t nRi = (ti + 1) / dTiles;
                    int64_t nT = (ti + 1) - nRi * dTiles;
                    IssueLoadX(xQue, xGm, aivMStart + chunkStart + nRi, nT, d, dTile, dAligned16);
                }

                int64_t ri = ti / dTiles;
                int64_t t = ti - ri * dTiles;
                int64_t gRow = aivMStart + chunkStart + ri;
                int64_t dOff = t * dTile;
                int64_t curD = (dOff + dTile <= d) ? dTile : (d - dOff);
                int64_t curDAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(curD));
                bool curAligned = dAligned16 && ((curD % 16) == 0);
                int32_t curD32 = static_cast<int32_t>(curD);
                int32_t yCnt = static_cast<int32_t>(curDAlign);

                if (hasPreMix && t == 0) {
                    w0 = preMixLocal.GetValue(ri * 4 + 0);
                    w1 = preMixLocal.GetValue(ri * 4 + 1);
                    w2 = preMixLocal.GetValue(ri * 4 + 2);
                    w3 = preMixLocal.GetValue(ri * 4 + 3);
                }

                LocalTensor<bfloat16_t> xIn = xQue.DeQue<bfloat16_t>();
                Cast(xF32, xIn, RoundMode::CAST_NONE, static_cast<int32_t>(4 * curDAlign));
                xQue.FreeTensor(xIn);
                PipeBarrier<PIPE_V>();

                if (hasPreMix) {
                    LocalTensor<bfloat16_t> yOut = yQue.AllocTensor<bfloat16_t>();
                    Muls(yF32, xF32[0], w0, yCnt);
                    PipeBarrier<PIPE_V>();
                    Axpy(yF32, xF32[curDAlign], w1, yCnt);
                    PipeBarrier<PIPE_V>();
                    Axpy(yF32, xF32[2 * curDAlign], w2, yCnt);
                    PipeBarrier<PIPE_V>();
                    Axpy(yF32, xF32[3 * curDAlign], w3, yCnt);
                    PipeBarrier<PIPE_V>();
                    Cast(yOut, yF32, RoundMode::CAST_RINT, yCnt);
                    yQue.EnQue(yOut);

                    yOut = yQue.DeQue<bfloat16_t>();
                    if (curAligned) {
                        DataCopyParams yp{1, static_cast<uint16_t>(curD / 16), 0, 0};
                        DataCopy(yGm[gRow * d + dOff], yOut, yp);
                    } else {
                        DataCopyExtParams yp;
                        yp.blockCount = 1;
                        yp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
                        yp.srcStride = 0;
                        yp.dstStride = 0;
                        DataCopyPad(yGm[gRow * d + dOff], yOut, yp);
                    }
                    yQue.FreeTensor(yOut);
                }

                // In-place Mul + pairwise Add fold (faster 1-cyc ops than 2-cyc MulAddDst, overlaps with y MTE3!)
                if (curD == curDAlign) {
                    Mul(xF32, xF32, xF32, 4 * curD32);
                } else {
                    for (int64_t h = 0; h < 4; h++) {
                        Mul(xF32[h * curDAlign], xF32[h * curDAlign], xF32[h * curDAlign], curD32);
                    }
                }
                PipeBarrier<PIPE_V>();
                Add(xF32[0], xF32[0], xF32[curDAlign], curD32);
                Add(xF32[2 * curDAlign], xF32[2 * curDAlign], xF32[3 * curDAlign], curD32);
                PipeBarrier<PIPE_V>();
                if (t == 0) {
                    Add(sqAcc, xF32[0], xF32[2 * curDAlign], curD32);
                } else {
                    Add(xF32[0], xF32[0], xF32[2 * curDAlign], curD32);
                    PipeBarrier<PIPE_V>();
                    Add(sqAcc, sqAcc, xF32[0], curD32);
                }
                PipeBarrier<PIPE_V>();

                // Tree-folded WholeReduceSum (4x faster than raw 40-repeat WholeReduceSum!)
                if (t == dTiles - 1) {
                    int32_t len = firstDAlign64;
                    // Halve down while even multiple of 128 and >= 512 (2560->1280->640->320 -> 5 repeats!)
                    while (len >= 512 && ((len & 127) == 0)) {
                        int32_t half = len >> 1;
                        Add(sqAcc, sqAcc, sqAcc[half], half);
                        PipeBarrier<PIPE_V>();
                        len = half;
                    }
                    int32_t nRep = len / 64;
                    WholeReduceSum(redWork, sqAcc, 64, nRep, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(sqRowBlocks[ri * 8], redWork, nRep, 1, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
            }

            if (hasPreMix) {
                SetFlag<HardEvent::S_MTE2>(evSM2);
                WaitFlag<HardEvent::S_MTE2>(evSM2);
            }

            uint64_t rsvd = 0;
            GatherMask(sqOut, sqRowBlocks, maskBit0, true, 8, {1, static_cast<uint16_t>(chunkRows), 1, 0}, rsvd);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            DataCopyExtParams sqP;
            sqP.blockCount = 1;
            sqP.blockLen = static_cast<uint32_t>(chunkRows * sizeof(float));
            sqP.srcStride = 0;
            sqP.dstStride = 0;
            DataCopyPad(wsSqSumGm[aivMStart + chunkStart], sqOut, sqP);
            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
        }
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR preMix, GM_ADDR y, GM_ADDR wsBase,
                                   const HcPreTilingData *tilingData, TPipe *pipe)
    {
        if ASCEND_IS_AIC {
            RunAic(x, wsBase, tilingData, pipe);
        } else {
            RunAiv(x, preMix, y, wsBase, tilingData, pipe);
        }
    }
};

// ==================== Step 2: All 40 AIVs B_MAX=128 Single-Batch Epilogue + Fast Scalar Sinkhorn (curB<=8) ====================
class HcPrePrefillStep2Epilogue {
public:
    __aicore__ inline void SigmoidFast(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                                       const LocalTensor<float> &ones, int32_t count)
    {
        Muls(dst, src, -1.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(dst, dst, count);
        PipeBarrier<PIPE_V>();
        Adds(dst, dst, 1.0f, count);
        PipeBarrier<PIPE_V>();
        int32_t nRep = count / 64;
        int32_t rem = count % 64;
        BinaryRepeatParams p{1, 0, 1, 8, 0, 8};
        if (nRep > 0) {
            Div(dst, ones, dst, 64, static_cast<uint8_t>(nRep), p);
        }
        if (rem > 0) {
            Div(dst[nRep * 64], ones, dst[nRep * 64], static_cast<uint64_t>(rem), 1, p);
        }
        PipeBarrier<PIPE_V>();
    }

    // Supports curB up to 128 (splits into <=64 + tail with ZERO extra barrier!)
    template <bool reduceMax>
    __aicore__ inline void ReduceCompactRows128(const LocalTensor<float> &out, const LocalTensor<float> &tmp,
                                                const LocalTensor<float> &in, int32_t curB, int32_t curBAlign)
    {
        uint8_t rs = static_cast<uint8_t>(curBAlign / 8);
        BinaryRepeatParams p4{1, 1, 1, rs, static_cast<uint8_t>(4 * rs), static_cast<uint8_t>(4 * rs)};
        BinaryRepeatParams p1{1, 1, 1, rs, rs, rs};
        int32_t m0 = (curB > 64) ? 64 : curB;
        int32_t m1 = curB - m0;
        if constexpr (reduceMax) {
            Max(out, in, in[curBAlign], m0, 4, p4);
            Max(tmp, in[2 * curBAlign], in[3 * curBAlign], m0, 4, p4);
            if (m1 > 0) {
                Max(out[64], in[64], in[curBAlign + 64], m1, 4, p4);
                Max(tmp[64], in[2 * curBAlign + 64], in[3 * curBAlign + 64], m1, 4, p4);
            }
            PipeBarrier<PIPE_V>();
            Max(out, out, tmp, m0, 4, p1);
            if (m1 > 0) {
                Max(out[64], out[64], tmp[64], m1, 4, p1);
            }
        } else {
            Add(out, in, in[curBAlign], m0, 4, p4);
            Add(tmp, in[2 * curBAlign], in[3 * curBAlign], m0, 4, p4);
            if (m1 > 0) {
                Add(out[64], in[64], in[curBAlign + 64], m1, 4, p4);
                Add(tmp[64], in[2 * curBAlign + 64], in[3 * curBAlign + 64], m1, 4, p4);
            }
            PipeBarrier<PIPE_V>();
            Add(out, out, tmp, m0, 4, p1);
            if (m1 > 0) {
                Add(out[64], out[64], tmp[64], m1, 4, p1);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReduceCompactCols128(const LocalTensor<float> &out, const LocalTensor<float> &tmp,
                                                const LocalTensor<float> &in, int32_t curB, int32_t curBAlign)
    {
        uint8_t rs = static_cast<uint8_t>(curBAlign / 8);
        BinaryRepeatParams p{1, 1, 1, rs, rs, rs};
        int32_t m0 = (curB > 64) ? 64 : curB;
        int32_t m1 = curB - m0;
        Add(out, in, in[4 * curBAlign], m0, 4, p);
        Add(tmp, in[8 * curBAlign], in[12 * curBAlign], m0, 4, p);
        if (m1 > 0) {
            Add(out[64], in[64], in[4 * curBAlign + 64], m1, 4, p);
            Add(tmp[64], in[8 * curBAlign + 64], in[12 * curBAlign + 64], m1, 4, p);
        }
        PipeBarrier<PIPE_V>();
        Add(out, out, tmp, m0, 4, p);
        if (m1 > 0) {
            Add(out[64], out[64], tmp[64], m1, 4, p);
        }
        PipeBarrier<PIPE_V>();
    }

    template <bool divide>
    __aicore__ inline void ApplyCompactRows128(const LocalTensor<float> &data, const LocalTensor<float> &rowVals,
                                               int32_t curB, int32_t curBAlign)
    {
        uint8_t rs = static_cast<uint8_t>(curBAlign / 8);
        BinaryRepeatParams p{1, 1, 1, static_cast<uint8_t>(4 * rs), static_cast<uint8_t>(4 * rs), rs};
        int32_t m0 = (curB > 64) ? 64 : curB;
        int32_t m1 = curB - m0;
        for (int32_t c = 0; c < 4; c++) {
            if constexpr (divide) {
                Div(data[c * curBAlign], data[c * curBAlign], rowVals, m0, 4, p);
                if (m1 > 0) {
                    Div(data[c * curBAlign + 64], data[c * curBAlign + 64], rowVals[64], m1, 4, p);
                }
            } else {
                Sub(data[c * curBAlign], data[c * curBAlign], rowVals, m0, 4, p);
                if (m1 > 0) {
                    Sub(data[c * curBAlign + 64], data[c * curBAlign + 64], rowVals[64], m1, 4, p);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplyCompactCols128(const LocalTensor<float> &data, const LocalTensor<float> &colVals,
                                               int32_t curB, int32_t curBAlign)
    {
        uint8_t rs = static_cast<uint8_t>(curBAlign / 8);
        BinaryRepeatParams p{1, 1, 1, rs, rs, rs};
        int32_t m0 = (curB > 64) ? 64 : curB;
        int32_t m1 = curB - m0;
        for (int32_t r = 0; r < 4; r++) {
            Div(data[r * 4 * curBAlign], data[r * 4 * curBAlign], colVals, m0, 4, p);
            if (m1 > 0) {
                Div(data[r * 4 * curBAlign + 64], data[r * 4 * curBAlign + 64], colVals[64], m1, 4, p);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void IssueLoadX2(TQue<QuePosition::VECIN, 2> &xQue, const GlobalTensor<bfloat16_t> &xGm,
                                       int64_t rowIdx, int64_t tIdx, int64_t d, int64_t dTile, bool dAligned16)
    {
        int64_t dOff = tIdx * dTile;
        int64_t curD = (dOff + dTile <= d) ? dTile : (d - dOff);
        bool curAligned = dAligned16 && ((curD % 16) == 0);
        LocalTensor<bfloat16_t> xIn = xQue.AllocTensor<bfloat16_t>();
        if (curAligned) {
            DataCopyParams cp{4, static_cast<uint16_t>(curD / 16), static_cast<uint16_t>((d - curD) / 16), 0};
            DataCopy(xIn, xGm[rowIdx * 4 * d + dOff], cp);
        } else {
            DataCopyExtParams cp;
            cp.blockCount = 4;
            cp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
            cp.srcStride = static_cast<uint32_t>((d - curD) * sizeof(bfloat16_t));
            cp.dstStride = 0;
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
            DataCopyPad(xIn, xGm[rowIdx * 4 * d + dOff], cp, pad);
        }
        xQue.EnQue(xIn);
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR hcScale, GM_ADDR hcBase, GM_ADDR y,
                                   GM_ADDR post, GM_ADDR combFrag, GM_ADDR pre, GM_ADDR wsBase,
                                   const HcPreTilingData *tilingData, TPipe *pipe)
    {
        if ASCEND_IS_AIC {
            return;
        }
        CrossCoreWaitFlag(OZ_FLAG_AIC_TO_AIV);

        int64_t bs = tilingData->bs;
        int64_t d = tilingData->d;
        int64_t k = tilingData->k;
        bool hasPreMix = (tilingData->hasPreMix != 0);
        bool hasPreOut = (tilingData->hasPreOut != 0);
        int64_t aivIdx = GetBlockIdx();
        int64_t mDim = 0, kDim = 0;
        OzPickGrid(bs, tilingData->cubeCoreNum, mDim, kDim);

        int64_t aivMStart = 0, aivMLen = 0;
        OzGetAivPartition(bs, tilingData->cubeCoreNum, aivIdx, aivMStart, aivMLen);
        if (aivMLen <= 0) {
            return;
        }

        uint64_t wsWBytes = OzCeilAlign64(static_cast<uint64_t>(OZ_N_HILO) * k * sizeof(bfloat16_t), 512);
        uint64_t wsMmBytes = OzCeilAlign64(static_cast<uint64_t>(kDim * bs) * OZ_MM_OUT_STRIDE * sizeof(float), 512);

        GlobalTensor<bfloat16_t> xGm;
        GlobalTensor<float> hcScaleGm;
        GlobalTensor<float> hcBaseGm;
        GlobalTensor<bfloat16_t> yGm;
        GlobalTensor<float> postGm;
        GlobalTensor<float> combFragGm;
        GlobalTensor<float> preGm;
        GlobalTensor<float> wsMmGm;
        GlobalTensor<float> wsSqSumGm;

        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x);
        hcScaleGm.SetGlobalBuffer((__gm__ float *)hcScale);
        hcBaseGm.SetGlobalBuffer((__gm__ float *)hcBase);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y);
        postGm.SetGlobalBuffer((__gm__ float *)post);
        combFragGm.SetGlobalBuffer((__gm__ float *)combFrag);
        preGm.SetGlobalBuffer((__gm__ float *)pre);
        wsMmGm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWBytes));
        wsSqSumGm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWBytes + wsMmBytes));

        // B_MAX = 128 when hasPreMix (1 SINGLE batch for M=4096's 103 rows/AIV!), 64 when !hasPreMix (for y UB headroom)
        int64_t bMax = hasPreMix ? 128 : 64;
        TBuf<QuePosition::VECCALC> sqSumBuf;
        TBuf<QuePosition::VECCALC> rsqrtBuf;
        TBuf<QuePosition::VECCALC> rsqrtBrcbBuf;
        TBuf<QuePosition::VECCALC> mmRawBuf;
        TBuf<QuePosition::VECCALC> mmTmpBuf;
        TBuf<QuePosition::VECCALC> mmSumBuf;
        TBuf<QuePosition::VECCALC> prePostBuf;
        TBuf<QuePosition::VECCALC> prePackBuf;
        TBuf<QuePosition::VECCALC> postPackBuf;
        TBuf<QuePosition::VECCALC> combRowBuf;
        TBuf<QuePosition::VECCALC> combEmBuf;
        TBuf<QuePosition::VECCALC> reduceBuf;
        TBuf<QuePosition::VECCALC> reduceTmpBuf;
        TBuf<QuePosition::VECCALC> hcBaseAllBuf;
        TBuf<QuePosition::VECCALC> hcBase2BrcbBuf;
        TBuf<QuePosition::VECCALC> constBuf;
        TBuf<QuePosition::VECCALC> maskPatBuf;

        pipe->InitBuffer(sqSumBuf, bMax * sizeof(float));
        pipe->InitBuffer(rsqrtBuf, bMax * sizeof(float));
        pipe->InitBuffer(rsqrtBrcbBuf, bMax * 8 * sizeof(float));
        pipe->InitBuffer(mmRawBuf, bMax * OZ_N_HILO * sizeof(float));
        if (kDim > 1) {
            pipe->InitBuffer(mmTmpBuf, bMax * OZ_N_HILO * sizeof(float));
        }
        pipe->InitBuffer(mmSumBuf, bMax * 24 * sizeof(float));
        pipe->InitBuffer(prePostBuf, bMax * 8 * sizeof(float));
        pipe->InitBuffer(prePackBuf, bMax * 4 * sizeof(float));
        pipe->InitBuffer(postPackBuf, bMax * 4 * sizeof(float));
        pipe->InitBuffer(combRowBuf, bMax * 16 * sizeof(float));
        pipe->InitBuffer(combEmBuf, 16 * bMax * sizeof(float));
        pipe->InitBuffer(reduceBuf, 4 * bMax * sizeof(float));
        pipe->InitBuffer(reduceTmpBuf, 4 * bMax * sizeof(float));
        pipe->InitBuffer(hcBaseAllBuf, 24 * sizeof(float));
        pipe->InitBuffer(hcBase2BrcbBuf, 16 * 8 * sizeof(float));
        pipe->InitBuffer(constBuf, 5 * 8 * sizeof(float));
        pipe->InitBuffer(maskPatBuf, 18 * 8 * sizeof(uint32_t));

        LocalTensor<float> sqSum = sqSumBuf.Get<float>();
        LocalTensor<float> rsqrt = rsqrtBuf.Get<float>();
        LocalTensor<float> rsqrtBrcb = rsqrtBrcbBuf.Get<float>();
        LocalTensor<float> mmRaw = mmRawBuf.Get<float>();
        LocalTensor<float> mmTmp;
        if (kDim > 1) {
            mmTmp = mmTmpBuf.Get<float>();
        }
        LocalTensor<float> mmSum = mmSumBuf.Get<float>();
        LocalTensor<float> prePost = prePostBuf.Get<float>();
        LocalTensor<float> prePack = prePackBuf.Get<float>();
        LocalTensor<float> postPack = postPackBuf.Get<float>();
        LocalTensor<float> combRow = combRowBuf.Get<float>();
        LocalTensor<float> combEm = combEmBuf.Get<float>();
        LocalTensor<float> reduceLocal = reduceBuf.Get<float>();
        LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();
        LocalTensor<float> hcBaseAll = hcBaseAllBuf.Get<float>();
        LocalTensor<float> hcBase2Brcb = hcBase2BrcbBuf.Get<float>();
        LocalTensor<float> cAll = constBuf.Get<float>();
        LocalTensor<float> ones = cAll[0];
        LocalTensor<float> scale01 = cAll[8];
        LocalTensor<float> base01 = cAll[16];
        LocalTensor<float> mul01 = cAll[24];
        LocalTensor<float> add01 = cAll[32];
        LocalTensor<uint32_t> maskPat = maskPatBuf.Get<uint32_t>();

        int64_t dTile = 2560;
        if (d <= 2560) {
            dTile = d;
        } else if (d <= 5120) {
            dTile = CeilAlign(CeilDiv(static_cast<int32_t>(d), 2), 16);
        }
        int64_t dTileAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(dTile));
        int64_t dTiles = CeilDiv(static_cast<int32_t>(d), static_cast<int32_t>(dTile));
        bool dAligned16 = ((d % 16) == 0);

        TQue<QuePosition::VECIN, 2> xQue;
        TQue<QuePosition::VECOUT, 2> yQue;
        TBuf<QuePosition::VECCALC> xF32Buf;
        TBuf<QuePosition::VECCALC> yF32Buf;
        LocalTensor<float> xF32;
        LocalTensor<float> yF32;
        if (!hasPreMix) {
            pipe->InitBuffer(xQue, 2, 4 * dTileAlign * sizeof(bfloat16_t));
            pipe->InitBuffer(yQue, 2, dTileAlign * sizeof(bfloat16_t));
            pipe->InitBuffer(xF32Buf, 4 * dTileAlign * sizeof(float));
            pipe->InitBuffer(yF32Buf, dTileAlign * sizeof(float));
            xF32 = xF32Buf.Get<float>();
            yF32 = yF32Buf.Get<float>();
        }

        float hcScale0 = hcScaleGm.GetValue(0);
        float hcScale1 = hcScaleGm.GetValue(1);
        float hcScale2 = hcScaleGm.GetValue(2);
        DataCopy(hcBaseAll, hcBaseGm, 24);
        event_t evM2V = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
        event_t evVM2 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE2));
        event_t evVM3 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE3));
        event_t evM3V = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE3_V));
        event_t evVS = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_S));
        event_t evSV = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_V));
        event_t evSM3 = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_MTE3));
        event_t evM3S = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE3_S));

        SetFlag<HardEvent::MTE2_V>(evM2V);
        WaitFlag<HardEvent::MTE2_V>(evM2V);

        Duplicate(ones, 1.0f, 8);
        DataCopy(base01, hcBaseAll[0], 8);
        Brcb(hcBase2Brcb, hcBaseAll[8], 2, {1, 8});
        for (uint32_t i = 0; i < 16; i++) {
            Duplicate(maskPat[i * 8], static_cast<uint32_t>(1u << i), 8);
        }
        Duplicate(maskPat[16 * 8], static_cast<uint32_t>(0x0000000Fu), 8);
        Duplicate(maskPat[17 * 8], static_cast<uint32_t>(0x000000F0u), 8);
        PipeBarrier<PIPE_V>();

        for (int32_t i = 0; i < 4; i++) {
            scale01.SetValue(i, hcScale0);
            scale01.SetValue(i + 4, hcScale1);
            mul01.SetValue(i, 1.0f);
            mul01.SetValue(i + 4, 2.0f);
            add01.SetValue(i, tilingData->hcEps);
            add01.SetValue(i + 4, 0.0f);
        }
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);

        float invK = 1.0f / static_cast<float>(k);

        for (int64_t rOff = 0; rOff < aivMLen; rOff += bMax) {
            int32_t curB = static_cast<int32_t>((rOff + bMax <= aivMLen) ? bMax : (aivMLen - rOff));
            int32_t curBAlign = RoundUp<float>(curB);
            int64_t gRow = aivMStart + rOff;

            DataCopyExtParams sqP;
            sqP.blockCount = 1;
            sqP.blockLen = static_cast<uint32_t>(curB * sizeof(float));
            sqP.srcStride = 0;
            sqP.dstStride = 0;
            DataCopyPadExtParams<float> sqPad{false, 0, 0, 0.0f};
            DataCopyPad(sqSum, wsSqSumGm[gRow], sqP, sqPad);

            DataCopyParams mmP;
            mmP.blockCount = static_cast<uint16_t>(curB);
            mmP.blockLen = static_cast<uint16_t>(OZ_N_HILO / 8); // 6 blocks
            mmP.srcStride = static_cast<uint16_t>((OZ_MM_OUT_STRIDE - OZ_N_HILO) / 8); // 10 blocks
            mmP.dstStride = 0;
            DataCopy(mmRaw, wsMmGm[gRow * OZ_MM_OUT_STRIDE], mmP);

            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);

            for (int64_t kb = 1; kb < kDim; kb++) {
                DataCopy(mmTmp, wsMmGm[(kb * bs + gRow) * OZ_MM_OUT_STRIDE], mmP);
                SetFlag<HardEvent::MTE2_V>(evM2V);
                WaitFlag<HardEvent::MTE2_V>(evM2V);
                Add(mmRaw, mmRaw, mmTmp, curB * static_cast<int32_t>(OZ_N_HILO));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(evVM2);
                WaitFlag<HardEvent::V_MTE2>(evVM2);
            }

            // 1. rsqrt[curB] = 1 / sqrt(sqSum / K + normEps)
            Muls(rsqrt, sqSum, invK, curBAlign);
            PipeBarrier<PIPE_V>();
            Adds(rsqrt, rsqrt, tilingData->normEps, curBAlign);
            PipeBarrier<PIPE_V>();
            Sqrt(rsqrt, rsqrt, curBAlign);
            PipeBarrier<PIPE_V>();
            Duplicate(rsqrtBrcb, 1.0f, curBAlign);
            PipeBarrier<PIPE_V>();
            Div(rsqrt, rsqrtBrcb, rsqrt, curBAlign);
            PipeBarrier<PIPE_V>();

            // 2. mmSum[curB, 24] = mm_hi + mm_lo (ONE instruction for curB <= 128!)
            BinaryRepeatParams addP{1, 1, 1, 3, 6, 6};
            Add(mmSum, mmRaw[0], mmRaw[24], 24, static_cast<uint8_t>(curB), addP);
            PipeBarrier<PIPE_V>();

            // 3. Split mmSum[curB, 24] -> prePost[curB, 8] and combRow[curB, 16]
            DataCopyParams ppSplit{static_cast<uint16_t>(curB), 1, 2, 0};
            DataCopy(prePost, mmSum[0], ppSplit);
            DataCopyParams cbSplit{static_cast<uint16_t>(curB), 2, 1, 0};
            DataCopy(combRow, mmSum[8], cbSplit);
            Brcb(rsqrtBrcb, rsqrt, static_cast<uint8_t>(CeilDiv(curB, 8)), {1, 8});
            PipeBarrier<PIPE_V>();

            // 4. Fused pre & post on prePost[curB, 8]
            Mul(prePost, prePost, rsqrtBrcb, curB * 8);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams brc8P{1, 1, 1, 1, 1, 0};
            Mul(prePost, prePost, scale01, 8, static_cast<uint8_t>(curB), brc8P);
            PipeBarrier<PIPE_V>();
            Add(prePost, prePost, base01, 8, static_cast<uint8_t>(curB), brc8P);
            PipeBarrier<PIPE_V>();
            SigmoidFast(prePost, prePost, ones, curB * 8);
            Mul(prePost, prePost, mul01, 8, static_cast<uint8_t>(curB), brc8P);
            PipeBarrier<PIPE_V>();
            Add(prePost, prePost, add01, 8, static_cast<uint8_t>(curB), brc8P);
            PipeBarrier<PIPE_V>();

            uint64_t rsvd = 0;
            GatherMask(postPack, prePost, maskPat[17 * 8], true, 8, {1, static_cast<uint16_t>(curB), 1, 0}, rsvd);
            if (hasPreOut || !hasPreMix) {
                GatherMask(prePack, prePost, maskPat[16 * 8], true, 8, {1, static_cast<uint16_t>(curB), 1, 0}, rsvd);
            }
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            {
                DataCopyExtParams pOut;
                pOut.blockCount = 1;
                pOut.blockLen = static_cast<uint32_t>(curB * 4 * sizeof(float));
                pOut.srcStride = 0;
                pOut.dstStride = 0;
                DataCopyPad(postGm[gRow * 4], postPack, pOut);
                if (hasPreOut) {
                    DataCopyPad(preGm[gRow * 4], prePack, pOut);
                }
            }

            // 5. Sinkhorn: Fast Scalar FP32 path for curB <= 8 (zero 220 barriers!), Vectorized B<=128 path for curB > 8
            if (false) {
                // Scale + bias + sub-max + Exp on vector (3 fast ops for <=128 floats), then 20 iters in FP32 registers!
                // combRow is [curB, 16], rsqrtBrcb is [curB, 8] -> mul blocks 0 and 1 by rsqrtBrcb
                BinaryRepeatParams mulR{1, 1, 1, 2, 2, 1};
                Mul(combRow[0], combRow[0], rsqrtBrcb, 8, static_cast<uint8_t>(curB), mulR);
                Mul(combRow[8], combRow[8], rsqrtBrcb, 8, static_cast<uint8_t>(curB), mulR);
                PipeBarrier<PIPE_V>();
                Muls(combRow, combRow, hcScale2, curB * 16);
                PipeBarrier<PIPE_V>();
                BinaryRepeatParams addB2{1, 1, 1, 2, 2, 0};
                Add(combRow, combRow, hcBaseAll[8], 16, static_cast<uint8_t>(curB), addB2);
                PipeBarrier<PIPE_V>();
                // Subtract per-row-of-4 max in scalar, then vector Exp, then 20 scalar Sinkhorn iterations!
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (int32_t ri = 0; ri < curB; ri++) {
                    for (int32_t r = 0; r < 4; r++) {
                        int32_t base = ri * 16 + r * 4;
                        float a0 = combRow.GetValue(base + 0);
                        float a1 = combRow.GetValue(base + 1);
                        float a2 = combRow.GetValue(base + 2);
                        float a3 = combRow.GetValue(base + 3);
                        float mx = a0 > a1 ? a0 : a1;
                        if (a2 > mx) mx = a2;
                        if (a3 > mx) mx = a3;
                        combRow.SetValue(base + 0, a0 - mx);
                        combRow.SetValue(base + 1, a1 - mx);
                        combRow.SetValue(base + 2, a2 - mx);
                        combRow.SetValue(base + 3, a3 - mx);
                    }
                }
                SetFlag<HardEvent::S_V>(evSV);
                WaitFlag<HardEvent::S_V>(evSV);
                Exp(combRow, combRow, curB * 16);
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);

                float eps = tilingData->hcEps;
                int64_t iters = tilingData->iterTimes;
                for (int32_t ri = 0; ri < curB; ri++) {
                    float m[16];
                    int32_t base = ri * 16;
                    for (int32_t j = 0; j < 16; j++) {
                        m[j] = combRow.GetValue(base + j);
                    }
                    // Softmax row normalize + eps
                    for (int32_t r = 0; r < 4; r++) {
                        float invS = 1.0f / (m[r*4+0] + m[r*4+1] + m[r*4+2] + m[r*4+3]);
                        m[r*4+0] = m[r*4+0] * invS + eps;
                        m[r*4+1] = m[r*4+1] * invS + eps;
                        m[r*4+2] = m[r*4+2] * invS + eps;
                        m[r*4+3] = m[r*4+3] * invS + eps;
                    }
                    // First col normalize
                    for (int32_t c = 0; c < 4; c++) {
                        float invS = 1.0f / (m[0+c] + m[4+c] + m[8+c] + m[12+c] + eps);
                        m[0+c] *= invS; m[4+c] *= invS; m[8+c] *= invS; m[12+c] *= invS;
                    }
                    for (int64_t it = 0; it < iters - 1; it++) {
                        for (int32_t r = 0; r < 4; r++) {
                            float invS = 1.0f / (m[r*4+0] + m[r*4+1] + m[r*4+2] + m[r*4+3] + eps);
                            m[r*4+0] *= invS; m[r*4+1] *= invS; m[r*4+2] *= invS; m[r*4+3] *= invS;
                        }
                        for (int32_t c = 0; c < 4; c++) {
                            float invS = 1.0f / (m[0+c] + m[4+c] + m[8+c] + m[12+c] + eps);
                            m[0+c] *= invS; m[4+c] *= invS; m[8+c] *= invS; m[12+c] *= invS;
                        }
                    }
                    for (int32_t j = 0; j < 16; j++) {
                        combRow.SetValue(base + j, m[j]);
                    }
                }
                SetFlag<HardEvent::S_MTE3>(evSM3);
                WaitFlag<HardEvent::S_MTE3>(evSM3);
                DataCopy(combFragGm[gRow * 16], combRow, curB * 16);
                SetFlag<HardEvent::MTE3_S>(evM3S);
                WaitFlag<HardEvent::MTE3_S>(evM3S);
            } else {
                // Vectorized B<=128 Single-Batch Compact Sinkhorn with Pairwise Tree Reductions!
                Duplicate(combEm, 0.0f, 16 * curBAlign);
                PipeBarrier<PIPE_V>();
                for (int32_t e = 0; e < 16; e++) {
                    GatherMask(combEm[e * curBAlign], combRow, maskPat[e * 8], true,
                               16, {1, static_cast<uint16_t>(curB), 2, 0}, rsvd);
                }
                PipeBarrier<PIPE_V>();

                uint8_t rowStride = static_cast<uint8_t>(curBAlign / 8);
                int32_t m0 = (curB > 64) ? 64 : curB;
                int32_t m1 = curB - m0;
                BinaryRepeatParams mulP{1, 1, 1, rowStride, rowStride, 0};
                Mul(combEm, combEm, rsqrt, m0, 16, mulP);
                if (m1 > 0) {
                    Mul(combEm[64], combEm[64], rsqrt[64], m1, 16, mulP);
                }
                PipeBarrier<PIPE_V>();
                Muls(combEm, combEm, hcScale2, 16 * curBAlign);
                PipeBarrier<PIPE_V>();
                BinaryRepeatParams biasP{1, 1, 0, rowStride, rowStride, 1};
                Add(combEm, combEm, hcBase2Brcb, m0, 16, biasP);
                if (m1 > 0) {
                    Add(combEm[64], combEm[64], hcBase2Brcb, m1, 16, biasP);
                }
                PipeBarrier<PIPE_V>();

                ReduceCompactRows128<true>(reduceLocal, reduceTmp, combEm, curB, curBAlign);
                ApplyCompactRows128<false>(combEm, reduceLocal, curB, curBAlign);
                Exp(combEm, combEm, 16 * curBAlign);
                PipeBarrier<PIPE_V>();
                ReduceCompactRows128<false>(reduceLocal, reduceTmp, combEm, curB, curBAlign);
                ApplyCompactRows128<true>(combEm, reduceLocal, curB, curBAlign);
                Adds(combEm, combEm, tilingData->hcEps, 16 * curBAlign);
                PipeBarrier<PIPE_V>();

                ReduceCompactCols128(reduceLocal, reduceTmp, combEm, curB, curBAlign);
                Adds(reduceLocal, reduceLocal, tilingData->hcEps, 4 * curBAlign);
                PipeBarrier<PIPE_V>();
                ApplyCompactCols128(combEm, reduceLocal, curB, curBAlign);

                for (int64_t iter = 0; iter < tilingData->iterTimes - 1; iter++) {
                    ReduceCompactRows128<false>(reduceLocal, reduceTmp, combEm, curB, curBAlign);
                    Adds(reduceLocal, reduceLocal, tilingData->hcEps, 4 * curBAlign);
                    PipeBarrier<PIPE_V>();
                    ApplyCompactRows128<true>(combEm, reduceLocal, curB, curBAlign);

                    ReduceCompactCols128(reduceLocal, reduceTmp, combEm, curB, curBAlign);
                    Adds(reduceLocal, reduceLocal, tilingData->hcEps, 4 * curBAlign);
                    PipeBarrier<PIPE_V>();
                    ApplyCompactCols128(combEm, reduceLocal, curB, curBAlign);
                }

                for (int32_t ri = 0; ri < curB; ri++) {
                    int32_t grpOff = (ri / 16) * 16;
                    int32_t inGrp = ri % 16;
                    int32_t grpRows = curB - grpOff;
                    if (grpRows > 16) {
                        grpRows = 16;
                    }
                    GatherMask(combRow[ri * 16], combEm[grpOff], maskPat[inGrp * 8], true,
                               grpRows, {1, 16, rowStride, 0}, rsvd);
                }
                PipeBarrier<PIPE_V>();

                SetFlag<HardEvent::V_MTE3>(evVM3);
                WaitFlag<HardEvent::V_MTE3>(evVM3);
                DataCopy(combFragGm[gRow * 16], combRow, curB * 16);
            }

            if (!hasPreMix) {
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                int64_t totalTiles = static_cast<int64_t>(curB) * dTiles;
                IssueLoadX2(xQue, xGm, gRow, 0, d, dTile, dAligned16);
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                for (int64_t ti = 0; ti < totalTiles; ti++) {
                    if (ti + 1 < totalTiles) {
                        int64_t nRi = (ti + 1) / dTiles;
                        int64_t nT = (ti + 1) - nRi * dTiles;
                        IssueLoadX2(xQue, xGm, gRow + nRi, nT, d, dTile, dAligned16);
                    }
                    int64_t ri = ti / dTiles;
                    int64_t t = ti - ri * dTiles;
                    int64_t rowIdx = gRow + ri;
                    int64_t dOff = t * dTile;
                    int64_t curD = (dOff + dTile <= d) ? dTile : (d - dOff);
                    int64_t curDAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(curD));
                    bool curAligned = dAligned16 && ((curD % 16) == 0);
                    if (t == 0) {
                        w0 = prePack.GetValue(ri * 4 + 0);
                        w1 = prePack.GetValue(ri * 4 + 1);
                        w2 = prePack.GetValue(ri * 4 + 2);
                        w3 = prePack.GetValue(ri * 4 + 3);
                    }
                    LocalTensor<bfloat16_t> xIn = xQue.DeQue<bfloat16_t>();
                    LocalTensor<bfloat16_t> yOut = yQue.AllocTensor<bfloat16_t>();
                    Cast(xF32, xIn, RoundMode::CAST_NONE, static_cast<int32_t>(4 * curDAlign));
                    xQue.FreeTensor(xIn);
                    PipeBarrier<PIPE_V>();
                    int32_t yCnt = static_cast<int32_t>(curDAlign);
                    Muls(yF32, xF32[0], w0, yCnt);
                    PipeBarrier<PIPE_V>();
                    Axpy(yF32, xF32[curDAlign], w1, yCnt);
                    PipeBarrier<PIPE_V>();
                    Axpy(yF32, xF32[2 * curDAlign], w2, yCnt);
                    PipeBarrier<PIPE_V>();
                    Axpy(yF32, xF32[3 * curDAlign], w3, yCnt);
                    PipeBarrier<PIPE_V>();
                    Cast(yOut, yF32, RoundMode::CAST_RINT, yCnt);
                    yQue.EnQue(yOut);

                    yOut = yQue.DeQue<bfloat16_t>();
                    if (curAligned) {
                        DataCopyParams yp{1, static_cast<uint16_t>(curD / 16), 0, 0};
                        DataCopy(yGm[rowIdx * d + dOff], yOut, yp);
                    } else {
                        DataCopyExtParams yp;
                        yp.blockCount = 1;
                        yp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
                        yp.srcStride = 0;
                        yp.dstStride = 0;
                        DataCopyPad(yGm[rowIdx * d + dOff], yOut, yp);
                    }
                    yQue.FreeTensor(yOut);
                }
            }

            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
        }
    }
};

} // namespace HcPre

#endif // HC_PRE_PREFILL_OZAKI_H