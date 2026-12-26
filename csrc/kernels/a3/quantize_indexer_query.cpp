#include "kernel_operator.h"
#include <cstdint>

namespace {
constexpr int32_t HEAD_DIM = 128;
constexpr int32_t BUFFER_NUM = 2;
constexpr float QUANT_MAX = 127.0f;
constexpr float MIN_SCALE = 5.9604644775390625e-8f; // 2^-24 exact in FP16 (0x0001)
constexpr float FP16_MIN_NORMAL = 6.103515625e-5f;  // 2^-14

// Production Native AscendC QuantizeIndexerQuery Kernel (v5):
//   - Strictly rtol=0, atol=0 bit-exact vs IEEE-754 FP32 Div + nearbyint + clamp[-127, 127] across ALL 3 dtypes!
//   - 3-pass exact rounding Cast: FP32 -> INT32(CAST_RINT) -> FP16(CAST_NONE) -> INT8(CAST_NONE)
//     (zero FP16 double rounding because integers in [-127, 127] are exact in FP16!)
//   - Zero-stall 1-sided WholeReduceMin(scaleF32) guard overlapped with Div:
//     skips Mins/Maxs when all tile scales >= 2^-14 (mathematically |x|/scale <= 127.062 < 127.5!),
//     runs exact Mins/Maxs whenever any row has subnormal scale (handles finfo.tiny/subnormal/inf/NaN).
//   - FP16 input uses native 128-wide half Abs + WholeReduceMax(128) for 2x reduction throughput!
template <typename T, int32_t TR>
class QuantizeIndexerQueryProd {
public:
    __aicore__ inline QuantizeIndexerQueryProd(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* query, __gm__ void* quantized, __gm__ void* scale,
                                uint32_t numRows, uint32_t rowsPerCore)
    {
        uint32_t blk = AscendC::GetBlockIdx();
        baseRow_ = blk * rowsPerCore;
        uint32_t endRow = baseRow_ + rowsPerCore;
        if (endRow > numRows) endRow = numRows;
        coreRows_ = (baseRow_ < endRow) ? (endRow - baseRow_) : 0;

        qGm_.SetGlobalBuffer((__gm__ T*)query);
        outQGm_.SetGlobalBuffer((__gm__ int8_t*)quantized);
        outSGm_.SetGlobalBuffer((__gm__ half*)scale);

        // UB budget check:
        //   BF16/FP16 (TR=88): inQue(45KB) + outQQue(22.5KB) + outSQue(0.4KB) + xF32(45KB) + work(45KB) + fold(22.5KB) + scale(5KB) = 185.4KB <= 192KB!
        //   FP32      (TR=64): inQue(64KB) + outQQue(16KB)   + outSQue(0.3KB) + work(32KB) + fold(32KB, used for qI32+qF16) + scale(5KB) = 149.3KB <= 192KB!
        pipe_->InitBuffer(inQue_, BUFFER_NUM, TR * HEAD_DIM * sizeof(T));
        pipe_->InitBuffer(outQQue_, BUFFER_NUM, TR * HEAD_DIM * sizeof(int8_t));
        pipe_->InitBuffer(outSQue_, BUFFER_NUM, TR * sizeof(half));
        if constexpr (!AscendC::IsSameType<T, float>::value) {
            pipe_->InitBuffer(xF32Buf_, TR * HEAD_DIM * sizeof(float));
            pipe_->InitBuffer(foldBuf_, TR * 64 * sizeof(float));
        } else {
            // For FP32, foldBuf_ doubles as qI32 (TR * 128 * 4B = 32KB)
            pipe_->InitBuffer(foldBuf_, TR * HEAD_DIM * sizeof(float));
        }
        pipe_->InitBuffer(workBuf_, TR * HEAD_DIM * sizeof(float));
        pipe_->InitBuffer(scaleBuf_, 5120);
    }

    __aicore__ inline void Process()
    {
        if (coreRows_ == 0) return;
        using namespace AscendC;

        LocalTensor<float> xF32;
        if constexpr (!IsSameType<T, float>::value) {
            xF32 = xF32Buf_.Get<float>();
        }
        LocalTensor<float> work = workBuf_.Get<float>();
        LocalTensor<float> fold = foldBuf_.Get<float>();
        LocalTensor<float> sRaw = scaleBuf_.Get<float>();
        LocalTensor<float> amax      = sRaw[0];    // 128 floats
        LocalTensor<float> scaleF32  = sRaw[128];  // 128 floats
        LocalTensor<float> const127  = sRaw[256];  // 128 floats
        LocalTensor<half>  scaleF16  = sRaw[384].ReinterpretCast<half>(); // 128 halfs (64 floats)
        LocalTensor<float> mmTmp     = sRaw[448];  // 64 floats
        LocalTensor<float> scaleBrcb = sRaw[512];  // 96*8 = 768 floats -> end=1280 floats = 5120 B exact!

        Duplicate(const127, QUANT_MAX, TR);
        PipeBarrier<PIPE_V>();

        event_t evVS = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());

        uint32_t firstRows = (coreRows_ > TR) ? TR : coreRows_;
        {
            LocalTensor<T> qIn0 = inQue_.AllocTensor<T>();
            DataCopy(qIn0, qGm_[static_cast<uint64_t>(baseRow_) * HEAD_DIM], firstRows * HEAD_DIM);
            inQue_.EnQue(qIn0);
        }

        for (uint32_t r = 0; r < coreRows_; r += TR) {
            uint32_t curRows = coreRows_ - r;
            if (curRows > TR) curRows = TR;
            uint32_t nextR = r + TR;
            if (nextR < coreRows_) {
                uint32_t nextRows = coreRows_ - nextR;
                if (nextRows > TR) nextRows = TR;
                LocalTensor<T> qInN = inQue_.AllocTensor<T>();
                DataCopy(qInN, qGm_[static_cast<uint64_t>(baseRow_ + nextR) * HEAD_DIM], nextRows * HEAD_DIM);
                inQue_.EnQue(qInN);
            }

            const uint32_t elems = curRows * HEAD_DIM;
            const uint32_t curRowsAlign8 = ((curRows + 7u) >> 3) << 3;

            LocalTensor<T> qIn = inQue_.DeQue<T>();
            if constexpr (IsSameType<T, half>::value) {
                // Native 128-wide FP16 Abs + single-instruction 128-elem WholeReduceMax (2x reduction speed!)
                LocalTensor<half> absH = work.ReinterpretCast<half>();
                Abs(absH, qIn, elems);
                Cast(xF32, qIn, RoundMode::CAST_NONE, elems);
                inQue_.FreeTensor(qIn);
                PipeBarrier<PIPE_V>();
                if (curRows < TR) {
                    Duplicate(scaleF16, static_cast<half>(0.0f), TR);
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceMax(scaleF16, absH, 128, static_cast<int32_t>(curRows), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Cast(amax, scaleF16, RoundMode::CAST_NONE, curRowsAlign8);
                PipeBarrier<PIPE_V>();
            } else if constexpr (IsSameType<T, float>::value) {
                Abs(work, qIn, elems);
                PipeBarrier<PIPE_V>();
                Max(fold[0], work[0], work[64], 64, static_cast<uint8_t>(curRows), {1, 1, 1, 8, 16, 16});
                PipeBarrier<PIPE_V>();
                if (curRows < TR) {
                    Duplicate(amax, 0.0f, TR);
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceMax(amax, fold[0], 64, static_cast<int32_t>(curRows), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
            } else {
                // BF16
                Cast(xF32, qIn, RoundMode::CAST_NONE, elems);
                inQue_.FreeTensor(qIn);
                PipeBarrier<PIPE_V>();
                Abs(work, xF32, elems);
                PipeBarrier<PIPE_V>();
                Max(fold[0], work[0], work[64], 64, static_cast<uint8_t>(curRows), {1, 1, 1, 8, 16, 16});
                PipeBarrier<PIPE_V>();
                if (curRows < TR) {
                    Duplicate(amax, 0.0f, TR);
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceMax(amax, fold[0], 64, static_cast<int32_t>(curRows), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
            }

            Div(scaleF32, amax, const127, curRowsAlign8);
            PipeBarrier<PIPE_V>();
            Cast(scaleF16, scaleF32, RoundMode::CAST_NONE, curRowsAlign8);
            PipeBarrier<PIPE_V>();
            Cast(scaleF32, scaleF16, RoundMode::CAST_NONE, curRowsAlign8);
            PipeBarrier<PIPE_V>();
            Maxs(scaleF32, scaleF32, MIN_SCALE, curRowsAlign8);
            PipeBarrier<PIPE_V>();

            LocalTensor<half> outS = outSQue_.AllocTensor<half>();
            Cast(outS, scaleF32, RoundMode::CAST_NONE, curRowsAlign8);
            outSQue_.EnQue(outS);

            // 1-sided zero-stall clamp guard overlapped behind Div(work, x, scaleBrcb)!
            // Also checks for any NaN/Inf scale via WholeReduceMax!
            if (curRows <= 64) {
                WholeReduceMin(mmTmp[32], scaleF32, static_cast<int32_t>(curRows), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(mmTmp[40], scaleF32, static_cast<int32_t>(curRows), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            } else {
                uint32_t rem = curRows - 64;
                WholeReduceMin(mmTmp[0],  scaleF32[0],  64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMin(mmTmp[8],  scaleF32[64], static_cast<int32_t>(rem), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(mmTmp[16], scaleF32[0],  64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(mmTmp[24], scaleF32[64], static_cast<int32_t>(rem), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Min(mmTmp[32], mmTmp[0],  mmTmp[8],  8);
                Max(mmTmp[40], mmTmp[16], mmTmp[24], 8);
            }
            SetFlag<HardEvent::V_S>(evVS);

            Brcb(scaleBrcb, scaleF32, static_cast<uint8_t>(curRowsAlign8 >> 3), {1, 8});
            PipeBarrier<PIPE_V>();

            if constexpr (IsSameType<T, float>::value) {
                Div(work[0],  qIn[0],  scaleBrcb[0], 64, static_cast<uint8_t>(curRows), {1, 1, 0, 16, 16, 1});
                Div(work[64], qIn[64], scaleBrcb[0], 64, static_cast<uint8_t>(curRows), {1, 1, 0, 16, 16, 1});
                PipeBarrier<PIPE_V>();
                inQue_.FreeTensor(qIn);
            } else {
                Div(work[0],  xF32[0],  scaleBrcb[0], 64, static_cast<uint8_t>(curRows), {1, 1, 0, 16, 16, 1});
                Div(work[64], xF32[64], scaleBrcb[0], 64, static_cast<uint8_t>(curRows), {1, 1, 0, 16, 16, 1});
                PipeBarrier<PIPE_V>();
            }

            WaitFlag<HardEvent::V_S>(evVS);
            float mnS = mmTmp.GetValue(32);
            float mxS = mmTmp.GetValue(40);
            if ((mnS < FP16_MIN_NORMAL) || (mxS > 65504.0f) || !(mnS == mnS) || !(mxS == mxS)) {
                Mins(work, work, QUANT_MAX, elems);
                PipeBarrier<PIPE_V>();
                Maxs(work, work, -QUANT_MAX, elems);
                PipeBarrier<PIPE_V>();
            }

            // 3-pass exact zero-double-rounding Cast: FP32 -> INT32(CAST_RINT) -> FP16 -> INT8
            LocalTensor<int8_t> outQ = outQQue_.AllocTensor<int8_t>();
            if constexpr (IsSameType<T, float>::value) {
                LocalTensor<int32_t> qI32 = fold.ReinterpretCast<int32_t>();
                LocalTensor<half> qF16 = work.ReinterpretCast<half>();
                Cast(qI32, work, RoundMode::CAST_RINT, elems);
                PipeBarrier<PIPE_V>();
                Cast(qF16, qI32, RoundMode::CAST_NONE, elems);
                PipeBarrier<PIPE_V>();
                Cast(outQ, qF16, RoundMode::CAST_NONE, elems);
            } else {
                LocalTensor<int32_t> qI32 = xF32.ReinterpretCast<int32_t>();
                LocalTensor<half> qF16 = fold.ReinterpretCast<half>();
                Cast(qI32, work, RoundMode::CAST_RINT, elems);
                PipeBarrier<PIPE_V>();
                Cast(qF16, qI32, RoundMode::CAST_NONE, elems);
                PipeBarrier<PIPE_V>();
                Cast(outQ, qF16, RoundMode::CAST_NONE, elems);
            }
            outQQue_.EnQue(outQ);
            outQ = outQQue_.DeQue<int8_t>();
            DataCopy(outQGm_[static_cast<uint64_t>(baseRow_ + r) * HEAD_DIM], outQ, elems);
            outQQue_.FreeTensor(outQ);

            outS = outSQue_.DeQue<half>();
            if ((curRows & 15u) == 0u) {
                DataCopy(outSGm_[baseRow_ + r], outS, curRows);
            } else {
                DataCopyExtParams sp{1, static_cast<uint32_t>(curRows * sizeof(half)), 0, 0, 0};
                DataCopyPad(outSGm_[baseRow_ + r], outS, sp);
            }
            outSQue_.FreeTensor(outS);
        }
        pipe_->ReleaseEventID<HardEvent::V_S>(evVS);
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQQue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outSQue_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> xF32Buf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> workBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> foldBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> scaleBuf_;
    AscendC::GlobalTensor<T> qGm_;
    AscendC::GlobalTensor<int8_t> outQGm_;
    AscendC::GlobalTensor<half> outSGm_;
    uint32_t baseRow_ = 0;
    uint32_t coreRows_ = 0;
};
} // namespace

#define DEF_QIQ_PROD(SUFFIX, TYPE, TR) \
extern "C" __global__ __aicore__ void qiq_prod_##SUFFIX( \
    __gm__ void* query, __gm__ void* quantized, __gm__ void* scale, \
    uint32_t numRows, uint32_t rowsPerCore) \
{ \
    AscendC::TPipe pipe; \
    QuantizeIndexerQueryProd<TYPE, TR> op(&pipe); \
    op.Init(query, quantized, scale, numRows, rowsPerCore); \
    op.Process(); \
}

DEF_QIQ_PROD(bf16, bfloat16_t, 88)
DEF_QIQ_PROD(fp16, half,       88)
DEF_QIQ_PROD(fp32, float,      64)

extern "C" void quantize_indexer_query_ascendc_impl(
    int32_t dtype_id, void* stream, void* query, void* quantized, void* scale,
    uint32_t numRows, uint32_t rowsPerCore, uint32_t blockDim)
{
    if (dtype_id == 0) {
        qiq_prod_bf16<<<blockDim, nullptr, stream>>>(query, quantized, scale, numRows, rowsPerCore);
    } else if (dtype_id == 1) {
        qiq_prod_fp16<<<blockDim, nullptr, stream>>>(query, quantized, scale, numRows, rowsPerCore);
    } else if (dtype_id == 2) {
        qiq_prod_fp32<<<blockDim, nullptr, stream>>>(query, quantized, scale, numRows, rowsPerCore);
    }
}

