#ifndef HC_PRE_DECODE_OZAKI_H
#define HC_PRE_DECODE_OZAKI_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "hc_pre_base.h"

namespace HcPre {
using namespace AscendC;

constexpr uint16_t DEC_FLAG_W_READY = 4;      // mode 2: paired 2 AIV -> 1 AIC
constexpr uint16_t DEC_FLAG_AIC_ALL = 5;      // mode 0: all AIC -> all AIC
constexpr uint16_t DEC_FLAG_AIC_TO_AIV = 6;   // mode 2: 1 AIC -> paired 2 AIV
constexpr uint16_t DEC_FLAG_PRE_READY = 8;    // mode 0: all AIV -> all AIV (pm0 fallback)
constexpr uint64_t DEC_N_HILO = 48;
constexpr uint64_t DEC_MM_STRIDE = 128;       // 512B aligned row stride per AIC partial

__aicore__ inline uint64_t DecCeilAlign64(uint64_t a, uint64_t b)
{
    return ((a + b - 1) / b) * b;
}

__aicore__ inline void DecGetPart(int64_t total, int64_t parts, int64_t idx, int64_t &start, int64_t &len)
{
    int64_t base = total / parts;
    int64_t rem = total % parts;
    start = idx * base + (idx < rem ? idx : rem);
    len = base + (idx < rem ? 1 : 0);
}

// ==================== Step 0: Paired 2-AIV -> 1-AIC W_hilo Cast (ZERO Global SyncAll!) ====================
class HcPreDecodeStep0WCast {
public:
    __aicore__ inline void Process(GM_ADDR hcFn, GM_ADDR wsBase, const HcPreTilingData *tilingData, TPipe *pipe)
    {
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(DEC_FLAG_W_READY);
            return;
        }
        int64_t k = tilingData->k;
        int64_t cubeCoreNum = tilingData->cubeCoreNum;
        int64_t aivIdx = GetBlockIdx();
        int64_t aicIdx = aivIdx >> 1;
        int64_t sub = aivIdx & 1; // 0 -> rows 0..11, 1 -> rows 12..23

        int64_t totalKBlocks = k / 16;
        int64_t kbStart = 0, kbLen = 0;
        DecGetPart(totalKBlocks, cubeCoreNum, aicIdx, kbStart, kbLen);
        int64_t myKStart = kbStart * 16;
        int64_t myKLen = kbLen * 16;

        int64_t maxKLen = ((totalKBlocks + cubeCoreNum - 1) / cubeCoreNum) * 16;
        uint64_t aicWBytes = DecCeilAlign64(static_cast<uint64_t>(DEC_N_HILO) * maxKLen * sizeof(bfloat16_t), 512);

        if (myKLen > 0) {
            GlobalTensor<float> hcFnGm;
            GlobalTensor<bfloat16_t> wsWGm;
            hcFnGm.SetGlobalBuffer((__gm__ float *)hcFn);
            wsWGm.SetGlobalBuffer((__gm__ bfloat16_t *)(wsBase + static_cast<uint64_t>(aicIdx) * aicWBytes));

            constexpr int64_t R_STEP = 12;
            constexpr int64_t K_STEP_MAX = 512;
            int64_t rOff = sub * R_STEP;

            TQue<QuePosition::VECIN, 2> wInQue;
            TQue<QuePosition::VECOUT, 2> wOutQue;
            TBuf<QuePosition::VECCALC> wHiF32Buf;
            pipe->InitBuffer(wInQue, 2, R_STEP * K_STEP_MAX * sizeof(float));
            pipe->InitBuffer(wOutQue, 2, (2 * R_STEP) * K_STEP_MAX * sizeof(bfloat16_t));
            pipe->InitBuffer(wHiF32Buf, R_STEP * K_STEP_MAX * sizeof(float));
            LocalTensor<float> wHiF32 = wHiF32Buf.Get<float>();

            {
                int64_t curK0 = (K_STEP_MAX <= myKLen) ? K_STEP_MAX : myKLen;
                LocalTensor<float> wIn0 = wInQue.AllocTensor<float>();
                DataCopyParams inP0{R_STEP, static_cast<uint16_t>(curK0 / 8), static_cast<uint16_t>((k - curK0) / 8), 0};
                DataCopy(wIn0, hcFnGm[rOff * k + myKStart], inP0);
                wInQue.EnQue(wIn0);
            }
            for (int64_t kOff = 0; kOff < myKLen; kOff += K_STEP_MAX) {
                int64_t curK = (kOff + K_STEP_MAX <= myKLen) ? K_STEP_MAX : (myKLen - kOff);
                if (kOff + K_STEP_MAX < myKLen) {
                    int64_t nKOff = kOff + K_STEP_MAX;
                    int64_t nCurK = (nKOff + K_STEP_MAX <= myKLen) ? K_STEP_MAX : (myKLen - nKOff);
                    LocalTensor<float> wInN = wInQue.AllocTensor<float>();
                    DataCopyParams inPN{R_STEP, static_cast<uint16_t>(nCurK / 8), static_cast<uint16_t>((k - nCurK) / 8), 0};
                    DataCopy(wInN, hcFnGm[rOff * k + myKStart + nKOff], inPN);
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
                DataCopyParams outP{R_STEP, static_cast<uint16_t>(curK / 16), 0, static_cast<uint16_t>((myKLen - curK) / 16)};
                DataCopy(wsWGm[rOff * myKLen + kOff], wOut[0], outP);
                DataCopy(wsWGm[(24 + rOff) * myKLen + kOff], wOut[R_STEP * curK], outP);
                wOutQue.FreeTensor(wOut);
            }
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(DEC_FLAG_W_READY);
    }
};

// ==================== Step 1: 20-AIC BF16 MmadA2 + Ozaki MmadAB || 40-AIV Wide-D 1-Tok PURE y! ====================
class HcPreDecodeStep1Concurrent {
public:
    __aicore__ inline void RunAic(GM_ADDR x, GM_ADDR wsBase, const HcPreTilingData *tilingData, TPipe *pipe)
    {
        int64_t bs = tilingData->bs;
        int64_t k = tilingData->k;
        int64_t cubeCoreNum = tilingData->cubeCoreNum;
        int64_t aicIdx = GetBlockIdx();

        int64_t totalKBlocks = k / 16;
        int64_t kbStart = 0, kbLen = 0;
        DecGetPart(totalKBlocks, cubeCoreNum, aicIdx, kbStart, kbLen);
        uint64_t myKStart = static_cast<uint64_t>(kbStart * 16);
        uint64_t myKLen = static_cast<uint64_t>(kbLen * 16);

        int64_t maxKLen = ((totalKBlocks + cubeCoreNum - 1) / cubeCoreNum) * 16;
        uint64_t aicWBytes = DecCeilAlign64(static_cast<uint64_t>(DEC_N_HILO) * maxKLen * sizeof(bfloat16_t), 512);
        uint64_t wsWTotalBytes = static_cast<uint64_t>(cubeCoreNum) * aicWBytes;
        uint64_t wsMmBytes = DecCeilAlign64(static_cast<uint64_t>(cubeCoreNum * bs) * DEC_MM_STRIDE * sizeof(float), 512);

        if (myKLen == 0) {
            CrossCoreSetFlag<0x0, PIPE_FIX>(DEC_FLAG_AIC_ALL);
            CrossCoreWaitFlag(DEC_FLAG_AIC_ALL);
            CrossCoreSetFlag<0x2, PIPE_FIX>(DEC_FLAG_AIC_TO_AIV);
            return;
        }

        GlobalTensor<bfloat16_t> xGm;
        GlobalTensor<bfloat16_t> wsWGm;
        GlobalTensor<float> wsMmGm;
        GlobalTensor<float> wsSqA2Gm; // [cubeCoreNum, 32, 16] floats
        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x);
        wsWGm.SetGlobalBuffer((__gm__ bfloat16_t *)(wsBase + static_cast<uint64_t>(aicIdx) * aicWBytes));
        wsMmGm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWTotalBytes));
        wsSqA2Gm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWTotalBytes + wsMmBytes));

        uint64_t curM = static_cast<uint64_t>(bs);
        uint64_t mAlign16 = DecCeilAlign64(curM, 16); // 16 or 32
        uint64_t mBlocks = mAlign16 / 16;
        constexpr uint64_t K_L1_MAX = 1024;
        constexpr uint64_t K_L0_MAX = 256;
        constexpr uint64_t L1A_SLOT_ELEMS = 32 * 1024;
        constexpr uint64_t L1B_SLOT_ELEMS = 48 * 1024;
        constexpr uint64_t L0AB_SLOT_ELEMS = 16384;
        constexpr uint64_t L0C_AB_OFFSET = 512; // 32 * 16 = 512 floats for A2!

        TBuf<TPosition::A1> l1aBuf;
        TBuf<TPosition::B1> l1bBuf;
        TBuf<TPosition::A2> l0aBuf;
        TBuf<TPosition::B2> l0bBuf;
        TBuf<TPosition::CO1> l0cBuf;
        pipe->InitBuffer(l1aBuf, L1A_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l1bBuf, L1B_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l0aBuf, L0AB_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l0bBuf, L0AB_SLOT_ELEMS * 2 * sizeof(bfloat16_t));
        pipe->InitBuffer(l0cBuf, (L0C_AB_OFFSET + 32 * 48) * sizeof(float));

        LocalTensor<bfloat16_t> l1a = l1aBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> l1b = l1bBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> l0a = l0aBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> l0b = l0bBuf.Get<bfloat16_t>();
        LocalTensor<float> l0c = l0cBuf.Get<float>();

        constexpr int32_t EV_L1 = 4;
        constexpr int32_t EV_L0A = 4;
        constexpr int32_t EV_L0B = 6;
        constexpr int32_t EV_M1M = 4;
        SetFlag<HardEvent::MTE1_MTE2>(EV_L1 + 0);
        SetFlag<HardEvent::MTE1_MTE2>(EV_L1 + 1);
        SetFlag<HardEvent::M_MTE1>(EV_L0A + 0);
        SetFlag<HardEvent::M_MTE1>(EV_L0A + 1);
        SetFlag<HardEvent::M_MTE1>(EV_L0B + 0);
        SetFlag<HardEvent::M_MTE1>(EV_L0B + 1);

        uint64_t numKSteps = (myKLen + K_L1_MAX - 1) / K_L1_MAX;
        uint64_t l1Step = 0;
        uint64_t l0aStep = 0;
        uint64_t l0bStep = 0;
        static constexpr IsResetLoad3dConfig LOAD3DV2_CFG = {true, true};

        {
            uint64_t curKL1 = (K_L1_MAX <= myKLen) ? K_L1_MAX : myKLen;
            WaitFlag<HardEvent::MTE1_MTE2>(EV_L1 + 0);
            Nd2NzParams aP;
            aP.ndNum = 1; aP.nValue = curM; aP.dValue = curKL1;
            aP.srcNdMatrixStride = 0; aP.srcDValue = static_cast<uint64_t>(k);
            aP.dstNzC0Stride = mAlign16; aP.dstNzNStride = 1; aP.dstNzMatrixStride = 0;
            DataCopy(l1a[0], xGm[myKStart], aP);

            Nd2NzParams bP;
            bP.ndNum = 1; bP.nValue = DEC_N_HILO; bP.dValue = curKL1;
            bP.srcNdMatrixStride = 0; bP.srcDValue = myKLen;
            bP.dstNzC0Stride = DEC_N_HILO; bP.dstNzNStride = 1; bP.dstNzMatrixStride = 0;
            DataCopy(l1b[0], wsWGm[0], bP);
            SetFlag<HardEvent::MTE2_MTE1>(EV_L1 + 0);
        }

        for (uint64_t kStep = 0; kStep < numKSteps; kStep++) {
            uint64_t kOff = kStep * K_L1_MAX;
            uint64_t curKL1 = (kOff + K_L1_MAX <= myKLen) ? K_L1_MAX : (myKLen - kOff);

            if (kStep + 1 < numKSteps) {
                uint64_t nKOff = (kStep + 1) * K_L1_MAX;
                uint64_t nKL1 = (nKOff + K_L1_MAX <= myKLen) ? K_L1_MAX : (myKLen - nKOff);
                uint64_t ns = (l1Step + 1) & 1;
                WaitFlag<HardEvent::MTE1_MTE2>(EV_L1 + ns);
                Nd2NzParams aP;
                aP.ndNum = 1; aP.nValue = curM; aP.dValue = nKL1;
                aP.srcNdMatrixStride = 0; aP.srcDValue = static_cast<uint64_t>(k);
                aP.dstNzC0Stride = mAlign16; aP.dstNzNStride = 1; aP.dstNzMatrixStride = 0;
                DataCopy(l1a[ns * L1A_SLOT_ELEMS], xGm[myKStart + nKOff], aP);

                Nd2NzParams bP;
                bP.ndNum = 1; bP.nValue = DEC_N_HILO; bP.dValue = nKL1;
                bP.srcNdMatrixStride = 0; bP.srcDValue = myKLen;
                bP.dstNzC0Stride = DEC_N_HILO; bP.dstNzNStride = 1; bP.dstNzMatrixStride = 0;
                DataCopy(l1b[ns * L1B_SLOT_ELEMS], wsWGm[nKOff], bP);
                SetFlag<HardEvent::MTE2_MTE1>(EV_L1 + ns);
            }

            uint64_t cs = l1Step & 1;
            WaitFlag<HardEvent::MTE2_MTE1>(EV_L1 + cs);

            for (uint64_t kL0Off = 0; kL0Off < curKL1; kL0Off += K_L0_MAX) {
                uint64_t curKL0 = (kL0Off + K_L0_MAX <= curKL1) ? K_L0_MAX : (curKL1 - kL0Off);
                bool isFirst = (kStep == 0 && kL0Off == 0);
                bool isLast = (kStep == numKSteps - 1 && kL0Off + curKL0 >= curKL1);

                uint64_t l0as = l0aStep & 1;
                WaitFlag<HardEvent::M_MTE1>(EV_L0A + l0as);
                {
                    LoadData3DParamsV2<bfloat16_t> ldA;
                    ldA.l1H = mBlocks; ldA.l1W = 16;
                    ldA.padList[0] = 0; ldA.padList[1] = 0; ldA.padList[2] = 0; ldA.padList[3] = 255;
                    ldA.mExtension = mAlign16; ldA.kExtension = curKL0;
                    ldA.mStartPt = 0; ldA.kStartPt = 0;
                    ldA.strideW = 1; ldA.strideH = 1;
                    ldA.filterW = 1; ldA.filterSizeW = 0;
                    ldA.filterH = 1; ldA.filterSizeH = 0;
                    ldA.dilationFilterW = 1; ldA.dilationFilterH = 1;
                    ldA.enTranspose = 0; ldA.fMatrixCtrl = 0;
                    ldA.channelSize = curKL0;
                    LoadData<bfloat16_t, LOAD3DV2_CFG>(
                        l0a[l0as * L0AB_SLOT_ELEMS],
                        l1a[cs * L1A_SLOT_ELEMS + mAlign16 * kL0Off],
                        ldA);
                }

                // MmadA2 (exact BF16 sqSum!)
                uint64_t l0bsA2 = l0bStep & 1;
                WaitFlag<HardEvent::M_MTE1>(EV_L0B + l0bsA2);
                {
                    LoadData2DParams ldA2B;
                    ldA2B.startIndex = 0;
                    ldA2B.repeatTimes = static_cast<uint16_t>(curKL0 / 16);
                    ldA2B.srcStride = static_cast<uint16_t>(mBlocks);
                    ldA2B.dstGap = 0;
                    ldA2B.ifTranspose = false;
                    for (uint64_t mOff = 0; mOff < mAlign16; mOff += 16) {
                        LoadData(
                            l0b[l0bsA2 * L0AB_SLOT_ELEMS + mOff * curKL0],
                            l1a[cs * L1A_SLOT_ELEMS + mAlign16 * kL0Off + mOff * 16],
                            ldA2B);
                    }
                }
                SetFlag<HardEvent::MTE1_M>(EV_M1M + l0bsA2);
                WaitFlag<HardEvent::MTE1_M>(EV_M1M + l0bsA2);
                {
                    MmadParams mmA2;
                    mmA2.m = 16; mmA2.n = 16; mmA2.k = curKL0;
                    mmA2.cmatrixInitVal = isFirst;
                    mmA2.cmatrixSource = false;
                    mmA2.unitFlag = isLast ? 0b11 : 0b10;
                    for (uint64_t mOff = 0; mOff < mAlign16; mOff += 16) {
                        Mmad(l0c[mOff * 16],
                             l0a[l0as * L0AB_SLOT_ELEMS + mOff * curKL0],
                             l0b[l0bsA2 * L0AB_SLOT_ELEMS + mOff * curKL0],
                             mmA2);
                    }
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(EV_L0B + l0bsA2);
                l0bStep++;

                // MmadAB (BF16 Ozaki 2-Term!)
                uint64_t l0bsAB = l0bStep & 1;
                WaitFlag<HardEvent::M_MTE1>(EV_L0B + l0bsAB);
                {
                    LoadData2DParams ldB;
                    ldB.startIndex = 0;
                    ldB.repeatTimes = static_cast<uint16_t>((DEC_N_HILO / 16) * (curKL0 / 16));
                    ldB.srcStride = 1;
                    ldB.dstGap = 0;
                    ldB.ifTranspose = false;
                    LoadData(l0b[l0bsAB * L0AB_SLOT_ELEMS], l1b[cs * L1B_SLOT_ELEMS + DEC_N_HILO * kL0Off], ldB);
                }
                SetFlag<HardEvent::MTE1_M>(EV_M1M + l0bsAB);
                WaitFlag<HardEvent::MTE1_M>(EV_M1M + l0bsAB);
                {
                    MmadParams mmAB;
                    mmAB.m = mAlign16; mmAB.n = DEC_N_HILO; mmAB.k = curKL0;
                    mmAB.cmatrixInitVal = isFirst;
                    mmAB.cmatrixSource = false;
                    mmAB.unitFlag = isLast ? 0b11 : 0b10;
                    Mmad(l0c[L0C_AB_OFFSET], l0a[l0as * L0AB_SLOT_ELEMS], l0b[l0bsAB * L0AB_SLOT_ELEMS], mmAB);
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(EV_L0B + l0bsAB);
                l0bStep++;
                SetFlag<HardEvent::M_MTE1>(EV_L0A + l0as);
                l0aStep++;
            }

            SetFlag<HardEvent::MTE1_MTE2>(EV_L1 + cs);
            l1Step++;
        }

        // Fixpipe A2 [curM, 16] NZ into per-AIC slot [aicIdx * 512]
        {
            DataCopyCO12DstParams fixA2;
            fixA2.nSize = 16;
            fixA2.mSize = curM;
            fixA2.quantPre = QuantMode_t::NoQuant;
            fixA2.nz2ndEn = false;
            fixA2.dstStride = 16;
            fixA2.srcStride = mAlign16;
            fixA2.unitFlag = 3;
            DataCopy(wsSqA2Gm[static_cast<uint64_t>(aicIdx) * 512], l0c[0], fixA2);
        }
        // Fixpipe AB [curM, 48] ND
        {
            DataCopyCO12DstParams fixAB;
            fixAB.nSize = DEC_N_HILO;
            fixAB.mSize = curM;
            fixAB.quantPre = QuantMode_t::NoQuant;
            fixAB.nz2ndEn = true;
            fixAB.dstStride = DEC_MM_STRIDE;
            fixAB.srcStride = mAlign16;
            fixAB.unitFlag = 3;
            SetFixpipeNz2ndFlag(1, 1, 1);
            DataCopy(wsMmGm[static_cast<uint64_t>(aicIdx * bs) * DEC_MM_STRIDE], l0c[L0C_AB_OFFSET], fixAB);
        }

        CrossCoreSetFlag<0x0, PIPE_FIX>(DEC_FLAG_AIC_ALL);
        CrossCoreWaitFlag(DEC_FLAG_AIC_ALL);
        CrossCoreSetFlag<0x2, PIPE_FIX>(DEC_FLAG_AIC_TO_AIV);

        WaitFlag<HardEvent::MTE1_MTE2>(EV_L1 + 0);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_L1 + 1);
        WaitFlag<HardEvent::M_MTE1>(EV_L0A + 0);
        WaitFlag<HardEvent::M_MTE1>(EV_L0A + 1);
        WaitFlag<HardEvent::M_MTE1>(EV_L0B + 0);
        WaitFlag<HardEvent::M_MTE1>(EV_L0B + 1);
    }

    // WIDE-D 1-TOKEN-PER-AIV PURE y! ZERO sqSum! ZERO AIV_ALL sync! (~1-2.5us completely hidden behind AIC!)
    __aicore__ inline void RunAiv(GM_ADDR x, GM_ADDR preMix, GM_ADDR y,
                                  const HcPreTilingData *tilingData, TPipe *pipe)
    {
        if (tilingData->hasPreMix != 0) {
            int64_t bs = tilingData->bs;
            int64_t d = tilingData->d;
            int64_t aivCoreNum = tilingData->cubeCoreNum * 2;
            int64_t aivIdx = GetBlockIdx();

            int64_t aivsPerTok = aivCoreNum / bs; // >= 1 since bs <= 32, aivCoreNum == 40
            if (aivIdx < bs * aivsPerTok) {
                int64_t tok = aivIdx / aivsPerTok;
                int64_t dSub = aivIdx % aivsPerTok;

                int64_t dUnit = ((d % 16) == 0) ? 16 : 8;
                int64_t dStartU = 0, dLenU = 0;
                DecGetPart(d / dUnit, aivsPerTok, dSub, dStartU, dLenU);
                int64_t myDStart = dStartU * dUnit;
                int64_t myDLen = dLenU * dUnit;

                if (myDLen > 0) {
                    GlobalTensor<bfloat16_t> xGm;
                    GlobalTensor<float> preMixGm;
                    GlobalTensor<bfloat16_t> yGm;
                    xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x);
                    preMixGm.SetGlobalBuffer((__gm__ float *)preMix);
                    yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y);

                    float w0 = preMixGm.GetValue(tok * 4 + 0);
                    float w1 = preMixGm.GetValue(tok * 4 + 1);
                    float w2 = preMixGm.GetValue(tok * 4 + 2);
                    float w3 = preMixGm.GetValue(tok * 4 + 3);

                    int64_t dTile = (myDLen <= 1280) ? myDLen : 1280;
                    int64_t dTileAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(dTile));
                    bool dAligned16 = ((d % 16) == 0);

                    TQue<QuePosition::VECIN, 2> xQue;
                    TQue<QuePosition::VECOUT, 2> yQue;
                    TBuf<QuePosition::VECCALC> xF32Buf;
                    TBuf<QuePosition::VECCALC> yF32Buf;
                    pipe->InitBuffer(xQue, 2, 4 * dTileAlign * sizeof(bfloat16_t));
                    pipe->InitBuffer(yQue, 2, dTileAlign * sizeof(bfloat16_t));
                    pipe->InitBuffer(xF32Buf, 4 * dTileAlign * sizeof(float));
                    pipe->InitBuffer(yF32Buf, dTileAlign * sizeof(float));

                    LocalTensor<float> xF32 = xF32Buf.Get<float>();
                    LocalTensor<float> yF32 = yF32Buf.Get<float>();

                    for (int64_t off = 0; off < myDLen; off += dTile) {
                        int64_t curD = (off + dTile <= myDLen) ? dTile : (myDLen - off);
                        int64_t curDAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(curD));
                        int64_t gD = myDStart + off;
                        bool curAligned = dAligned16 && ((curD % 16) == 0) && ((gD % 16) == 0);

                        LocalTensor<bfloat16_t> xIn = xQue.AllocTensor<bfloat16_t>();
                        if (curAligned) {
                            DataCopyParams cp{4, static_cast<uint16_t>(curD / 16), static_cast<uint16_t>((d - curD) / 16), 0};
                            DataCopy(xIn, xGm[tok * 4 * d + gD], cp);
                        } else {
                            DataCopyExtParams cp;
                            cp.blockCount = 4;
                            cp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
                            cp.srcStride = static_cast<uint32_t>((d - curD) * sizeof(bfloat16_t));
                            cp.dstStride = 0;
                            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
                            DataCopyPad(xIn, xGm[tok * 4 * d + gD], cp, pad);
                        }
                        xQue.EnQue(xIn);

                        xIn = xQue.DeQue<bfloat16_t>();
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
                            DataCopy(yGm[tok * d + gD], yOut, yp);
                        } else {
                            DataCopyExtParams yp;
                            yp.blockCount = 1;
                            yp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
                            yp.srcStride = 0;
                            yp.dstStride = 0;
                            DataCopyPad(yGm[tok * d + gD], yOut, yp);
                        }
                        yQue.FreeTensor(yOut);
                    }
                }
            }
        }
        // Wait ONLY for AICs (ZERO AIV_ALL sync needed!)
        CrossCoreWaitFlag(DEC_FLAG_AIC_TO_AIV);
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR preMix, GM_ADDR y, GM_ADDR wsBase,
                                   const HcPreTilingData *tilingData, TPipe *pipe)
    {
        if ASCEND_IS_AIC {
            RunAic(x, wsBase, tilingData, pipe);
        } else {
            RunAiv(x, preMix, y, tilingData, pipe);
        }
    }
};

// ==================== Step 2: 1 Token/AIV Reduce mm + A2 Diagonal + Scalar 4x4 Sinkhorn ====================
class HcPreDecodeStep2Finalize {
public:
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR hcScale, GM_ADDR hcBase, GM_ADDR y,
                                   GM_ADDR post, GM_ADDR combFrag, GM_ADDR pre, GM_ADDR wsBase,
                                   const HcPreTilingData *tilingData, TPipe *pipe)
    {
        if ASCEND_IS_AIC {
            return;
        }
        int64_t bs = tilingData->bs;
        int64_t d = tilingData->d;
        int64_t k = tilingData->k;
        bool hasPreMix = (tilingData->hasPreMix != 0);
        bool hasPreOut = (tilingData->hasPreOut != 0);
        int64_t cubeCoreNum = tilingData->cubeCoreNum;
        int64_t aivCoreNum = cubeCoreNum * 2;
        int64_t aivIdx = GetBlockIdx();

        int64_t totalKBlocks = k / 16;
        int64_t maxKLen = ((totalKBlocks + cubeCoreNum - 1) / cubeCoreNum) * 16;
        uint64_t wsWTotalBytes = static_cast<uint64_t>(cubeCoreNum) *
            DecCeilAlign64(static_cast<uint64_t>(DEC_N_HILO) * maxKLen * sizeof(bfloat16_t), 512);
        uint64_t wsMmBytes = DecCeilAlign64(static_cast<uint64_t>(cubeCoreNum * bs) * DEC_MM_STRIDE * sizeof(float), 512);
        uint64_t wsSqBytes = DecCeilAlign64(static_cast<uint64_t>(cubeCoreNum) * 512 * sizeof(float), 512);

        GlobalTensor<bfloat16_t> xGm;
        GlobalTensor<float> hcScaleGm;
        GlobalTensor<float> hcBaseGm;
        GlobalTensor<bfloat16_t> yGm;
        GlobalTensor<float> postGm;
        GlobalTensor<float> combFragGm;
        GlobalTensor<float> preGm;
        GlobalTensor<float> wsMmGm;
        GlobalTensor<float> wsSqA2Gm;
        GlobalTensor<float> wsPreGm;

        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x);
        hcScaleGm.SetGlobalBuffer((__gm__ float *)hcScale);
        hcBaseGm.SetGlobalBuffer((__gm__ float *)hcBase);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y);
        postGm.SetGlobalBuffer((__gm__ float *)post);
        combFragGm.SetGlobalBuffer((__gm__ float *)combFrag);
        preGm.SetGlobalBuffer((__gm__ float *)pre);
        wsMmGm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWTotalBytes));
        wsSqA2Gm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWTotalBytes + wsMmBytes));
        wsPreGm.SetGlobalBuffer((__gm__ float *)(wsBase + wsWTotalBytes + wsMmBytes + wsSqBytes));

        if (aivIdx < bs) {
            int64_t r = aivIdx;

            TBuf<QuePosition::VECCALC> mmPartBuf;  // 20 * 48 floats
            TBuf<QuePosition::VECCALC> sqPartBuf;  // 20 * 16 floats (only row r from each of 20 AICs!)
            TBuf<QuePosition::VECCALC> vecTmpBuf;  // 64 floats

            pipe->InitBuffer(mmPartBuf, cubeCoreNum * DEC_N_HILO * sizeof(float));
            pipe->InitBuffer(sqPartBuf, cubeCoreNum * 16 * sizeof(float));
            pipe->InitBuffer(vecTmpBuf, 64 * sizeof(float));

            LocalTensor<float> mmPart = mmPartBuf.Get<float>();
            LocalTensor<float> sqPart = sqPartBuf.Get<float>();
            LocalTensor<float> vTmp = vecTmpBuf.Get<float>();
            LocalTensor<float> baseUb = vTmp[0];   // 24 floats
            LocalTensor<float> ppUb = vTmp[24];    // 8 floats
            LocalTensor<float> combUb = vTmp[32];  // 16 floats

            // Load 20 AIC mm partials [20, 48] + 20 AIC A2 rows [20, 16] + hcBase[24] in 3 tiny DataCopys!
            DataCopyParams mmP;
            mmP.blockCount = static_cast<uint16_t>(cubeCoreNum);
            mmP.blockLen = static_cast<uint16_t>(DEC_N_HILO / 8); // 6 blocks
            mmP.srcStride = static_cast<uint16_t>((bs * DEC_MM_STRIDE - DEC_N_HILO) / 8);
            mmP.dstStride = 0;
            DataCopy(mmPart, wsMmGm[r * DEC_MM_STRIDE], mmP);

            DataCopyParams sqP;
            sqP.blockCount = static_cast<uint16_t>(cubeCoreNum);
            sqP.blockLen = 2; // 16 floats = 2 blocks
            sqP.srcStride = (512 - 16) / 8; // 62 blocks
            sqP.dstStride = 0;
            DataCopy(sqPart, wsSqA2Gm[r * 16], sqP);

            DataCopy(baseUb, hcBaseGm[0], 24);

            event_t evM2V = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
            event_t evVS  = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_S>());
            event_t evSV  = static_cast<event_t>(pipe->AllocEventID<HardEvent::S_V>());
            event_t evSM3 = static_cast<event_t>(pipe->AllocEventID<HardEvent::S_MTE3>());
            event_t evM3S = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_S>());

            float hcScale0 = hcScaleGm.GetValue(0);
            float hcScale1 = hcScaleGm.GetValue(1);
            float hcScale2 = hcScaleGm.GetValue(2);

            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);

            // Binary-tree reduce 20 AIC partials of BOTH mm[48] and sqA2[16] simultaneously!
            int32_t rem = static_cast<int32_t>(cubeCoreNum);
            while (rem > 1) {
                int32_t h = rem >> 1;
                Add(mmPart[0], mmPart[0], mmPart[(rem - h) * DEC_N_HILO], h * static_cast<int32_t>(DEC_N_HILO));
                Add(sqPart[0], sqPart[0], sqPart[(rem - h) * 16], h * 16);
                PipeBarrier<PIPE_V>();
                rem -= h;
            }

            // mm[0..23] = mm_hi + mm_lo AND rsqrt on sqPart[0..15] simultaneously!
            Add(mmPart[0], mmPart[0], mmPart[24], 24);
            Muls(sqPart[0], sqPart[0], 1.0f / static_cast<float>(k), 16);
            PipeBarrier<PIPE_V>();
            Adds(sqPart[0], sqPart[0], tilingData->normEps, 16);
            PipeBarrier<PIPE_V>();
            Sqrt(sqPart[0], sqPart[0], 16);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            float rsqrtVal = 1.0f / sqPart.GetValue(r & 15);

            float rs0 = rsqrtVal * hcScale0;
            float rs1 = rsqrtVal * hcScale1;
            float rs2 = rsqrtVal * hcScale2;
            for (int32_t i = 0; i < 4; i++) {
                ppUb.SetValue(i, -(mmPart.GetValue(i) * rs0 + baseUb.GetValue(i)));
                ppUb.SetValue(4 + i, -(mmPart.GetValue(4 + i) * rs1 + baseUb.GetValue(4 + i)));
            }
            for (int32_t row = 0; row < 4; row++) {
                float v0 = mmPart.GetValue(8 + row * 4 + 0) * rs2 + baseUb.GetValue(8 + row * 4 + 0);
                float v1 = mmPart.GetValue(8 + row * 4 + 1) * rs2 + baseUb.GetValue(8 + row * 4 + 1);
                float v2 = mmPart.GetValue(8 + row * 4 + 2) * rs2 + baseUb.GetValue(8 + row * 4 + 2);
                float v3 = mmPart.GetValue(8 + row * 4 + 3) * rs2 + baseUb.GetValue(8 + row * 4 + 3);
                float mx = v0 > v1 ? v0 : v1;
                if (v2 > mx) mx = v2;
                if (v3 > mx) mx = v3;
                combUb.SetValue(row * 4 + 0, v0 - mx);
                combUb.SetValue(row * 4 + 1, v1 - mx);
                combUb.SetValue(row * 4 + 2, v2 - mx);
                combUb.SetValue(row * 4 + 3, v3 - mx);
            }
            SetFlag<HardEvent::S_V>(evSV);
            WaitFlag<HardEvent::S_V>(evSV);

            Exp(vTmp[24], vTmp[24], 24);
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);

            float eps = tilingData->hcEps;
            for (int32_t i = 0; i < 4; i++) {
                float ePre = ppUb.GetValue(i);
                float ePost = ppUb.GetValue(4 + i);
                vTmp.SetValue(i, 1.0f / (1.0f + ePre) + eps);
                vTmp.SetValue(8 + i, 2.0f / (1.0f + ePost));
            }

            float m[16];
            for (int32_t j = 0; j < 16; j++) {
                m[j] = combUb.GetValue(j);
            }
            {
                float r0 = 1.0f / (m[0] + m[1] + m[2] + m[3]);
                float r1 = 1.0f / (m[4] + m[5] + m[6] + m[7]);
                float r2 = 1.0f / (m[8] + m[9] + m[10] + m[11]);
                float r3 = 1.0f / (m[12] + m[13] + m[14] + m[15]);
                m[0]=m[0]*r0+eps; m[1]=m[1]*r0+eps; m[2]=m[2]*r0+eps; m[3]=m[3]*r0+eps;
                m[4]=m[4]*r1+eps; m[5]=m[5]*r1+eps; m[6]=m[6]*r1+eps; m[7]=m[7]*r1+eps;
                m[8]=m[8]*r2+eps; m[9]=m[9]*r2+eps; m[10]=m[10]*r2+eps; m[11]=m[11]*r2+eps;
                m[12]=m[12]*r3+eps; m[13]=m[13]*r3+eps; m[14]=m[14]*r3+eps; m[15]=m[15]*r3+eps;
                float c0 = 1.0f / (m[0] + m[4] + m[8] + m[12] + eps);
                float c1 = 1.0f / (m[1] + m[5] + m[9] + m[13] + eps);
                float c2 = 1.0f / (m[2] + m[6] + m[10] + m[14] + eps);
                float c3 = 1.0f / (m[3] + m[7] + m[11] + m[15] + eps);
                m[0]*=c0; m[4]*=c0; m[8]*=c0; m[12]*=c0;
                m[1]*=c1; m[5]*=c1; m[9]*=c1; m[13]*=c1;
                m[2]*=c2; m[6]*=c2; m[10]*=c2; m[14]*=c2;
                m[3]*=c3; m[7]*=c3; m[11]*=c3; m[15]*=c3;
            }
            int64_t iters = tilingData->iterTimes;
            for (int64_t it = 0; it < iters - 1; it++) {
                float r0 = 1.0f / (m[0] + m[1] + m[2] + m[3] + eps);
                float r1 = 1.0f / (m[4] + m[5] + m[6] + m[7] + eps);
                float r2 = 1.0f / (m[8] + m[9] + m[10] + m[11] + eps);
                float r3 = 1.0f / (m[12] + m[13] + m[14] + m[15] + eps);
                m[0]*=r0; m[1]*=r0; m[2]*=r0; m[3]*=r0;
                m[4]*=r1; m[5]*=r1; m[6]*=r1; m[7]*=r1;
                m[8]*=r2; m[9]*=r2; m[10]*=r2; m[11]*=r2;
                m[12]*=r3; m[13]*=r3; m[14]*=r3; m[15]*=r3;
                float c0 = 1.0f / (m[0] + m[4] + m[8] + m[12] + eps);
                float c1 = 1.0f / (m[1] + m[5] + m[9] + m[13] + eps);
                float c2 = 1.0f / (m[2] + m[6] + m[10] + m[14] + eps);
                float c3 = 1.0f / (m[3] + m[7] + m[11] + m[15] + eps);
                m[0]*=c0; m[4]*=c0; m[8]*=c0; m[12]*=c0;
                m[1]*=c1; m[5]*=c1; m[9]*=c1; m[13]*=c1;
                m[2]*=c2; m[6]*=c2; m[10]*=c2; m[14]*=c2;
                m[3]*=c3; m[7]*=c3; m[11]*=c3; m[15]*=c3;
            }
            for (int32_t j = 0; j < 16; j++) {
                combUb.SetValue(j, m[j]);
            }

            SetFlag<HardEvent::S_MTE3>(evSM3);
            WaitFlag<HardEvent::S_MTE3>(evSM3);

            DataCopyExtParams p4;
            p4.blockCount = 1;
            p4.blockLen = 4 * sizeof(float);
            p4.srcStride = 0;
            p4.dstStride = 0;
            DataCopyPad(postGm[r * 4], vTmp[8], p4);
            if (hasPreOut) {
                DataCopyPad(preGm[r * 4], vTmp[0], p4);
            }
            if (!hasPreMix) {
                DataCopyPad(wsPreGm[r * 4], vTmp[0], p4);
            }
            DataCopy(combFragGm[r * 16], combUb, 16);

            SetFlag<HardEvent::MTE3_S>(evM3S);
            WaitFlag<HardEvent::MTE3_S>(evM3S);
            pipe->ReleaseEventID<HardEvent::MTE2_V>(evM2V);
            pipe->ReleaseEventID<HardEvent::V_S>(evVS);
            pipe->ReleaseEventID<HardEvent::S_V>(evSV);
            pipe->ReleaseEventID<HardEvent::S_MTE3>(evSM3);
            pipe->ReleaseEventID<HardEvent::MTE3_S>(evM3S);
        }

        // Wide-D 1-tok-per-AIV y fallback when !hasPreMix!
        if (!hasPreMix) {
            CrossCoreSetFlag<0x0, PIPE_MTE3>(DEC_FLAG_PRE_READY);
            CrossCoreWaitFlag(DEC_FLAG_PRE_READY);

            int64_t aivsPerTok = aivCoreNum / bs;
            if (aivIdx < bs * aivsPerTok) {
                int64_t tok = aivIdx / aivsPerTok;
                int64_t dSub = aivIdx % aivsPerTok;
                int64_t dUnit = ((d % 16) == 0) ? 16 : 8;
                int64_t dStartU = 0, dLenU = 0;
                DecGetPart(d / dUnit, aivsPerTok, dSub, dStartU, dLenU);
                int64_t myDStart = dStartU * dUnit;
                int64_t myDLen = dLenU * dUnit;

                if (myDLen > 0) {
                    float w0 = wsPreGm.GetValue(tok * 4 + 0);
                    float w1 = wsPreGm.GetValue(tok * 4 + 1);
                    float w2 = wsPreGm.GetValue(tok * 4 + 2);
                    float w3 = wsPreGm.GetValue(tok * 4 + 3);

                    int64_t dTile = (myDLen <= 1280) ? myDLen : 1280;
                    int64_t dTileAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(dTile));
                    bool dAligned16 = ((d % 16) == 0);

                    TQue<QuePosition::VECIN, 2> xQue;
                    TQue<QuePosition::VECOUT, 2> yQue;
                    TBuf<QuePosition::VECCALC> xF32Buf;
                    TBuf<QuePosition::VECCALC> yF32Buf;
                    pipe->InitBuffer(xQue, 2, 4 * dTileAlign * sizeof(bfloat16_t));
                    pipe->InitBuffer(yQue, 2, dTileAlign * sizeof(bfloat16_t));
                    pipe->InitBuffer(xF32Buf, 4 * dTileAlign * sizeof(float));
                    pipe->InitBuffer(yF32Buf, dTileAlign * sizeof(float));

                    LocalTensor<float> xF32 = xF32Buf.Get<float>();
                    LocalTensor<float> yF32 = yF32Buf.Get<float>();

                    for (int64_t off = 0; off < myDLen; off += dTile) {
                        int64_t curD = (off + dTile <= myDLen) ? dTile : (myDLen - off);
                        int64_t curDAlign = RoundUp<bfloat16_t>(static_cast<int32_t>(curD));
                        int64_t gD = myDStart + off;
                        bool curAligned = dAligned16 && ((curD % 16) == 0) && ((gD % 16) == 0);

                        LocalTensor<bfloat16_t> xIn = xQue.AllocTensor<bfloat16_t>();
                        if (curAligned) {
                            DataCopyParams cp{4, static_cast<uint16_t>(curD / 16), static_cast<uint16_t>((d - curD) / 16), 0};
                            DataCopy(xIn, xGm[tok * 4 * d + gD], cp);
                        } else {
                            DataCopyExtParams cp;
                            cp.blockCount = 4;
                            cp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
                            cp.srcStride = static_cast<uint32_t>((d - curD) * sizeof(bfloat16_t));
                            cp.dstStride = 0;
                            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
                            DataCopyPad(xIn, xGm[tok * 4 * d + gD], cp, pad);
                        }
                        xQue.EnQue(xIn);

                        xIn = xQue.DeQue<bfloat16_t>();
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
                            DataCopy(yGm[tok * d + gD], yOut, yp);
                        } else {
                            DataCopyExtParams yp;
                            yp.blockCount = 1;
                            yp.blockLen = static_cast<uint32_t>(curD * sizeof(bfloat16_t));
                            yp.srcStride = 0;
                            yp.dstStride = 0;
                            DataCopyPad(yGm[tok * d + gD], yOut, yp);
                        }
                        yQue.FreeTensor(yOut);
                    }
                }
            }
        }
    }
};

} // namespace HcPre

#endif // HC_PRE_DECODE_OZAKI_H