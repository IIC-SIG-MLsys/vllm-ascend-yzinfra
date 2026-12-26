// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include <tuple>
#include <vector>

extern "C" void quantize_indexer_query_ascendc_impl(
    int32_t dtype_id, void* stream, void* query, void* quantized, void* scale,
    uint32_t numRows, uint32_t rowsPerCore, uint32_t blockDim);

namespace vllm_ascend {
namespace {

std::tuple<at::Tensor, at::Tensor> quantize_indexer_query_ascendc(const at::Tensor& query)
{
    TORCH_CHECK(query.dim() >= 1 && query.size(-1) == 128,
                "quantize_indexer_query_ascendc expects last dim == 128");
    int32_t dtype_id = -1;
    if (query.scalar_type() == at::kBFloat16) {
        dtype_id = 0;
    } else if (query.scalar_type() == at::kHalf) {
        dtype_id = 1;
    } else if (query.scalar_type() == at::kFloat) {
        dtype_id = 2;
    } else {
        TORCH_CHECK(false, "quantize_indexer_query_ascendc expects bf16/fp16/fp32");
    }

    c10_npu::NPUGuard guard(query.device());
    at::Tensor q = query.is_contiguous() ? query : query.contiguous();
    auto sizes = q.sizes();
    int64_t num_rows64 = q.numel() / 128;
    at::Tensor out_q = at::empty(sizes, q.options().dtype(at::kChar));
    std::vector<int64_t> s_sizes(sizes.begin(), sizes.end() - 1);
    at::Tensor out_s = at::empty(s_sizes, q.options().dtype(at::kHalf));
    if (num_rows64 == 0) {
        return {out_q, out_s};
    }

    uint32_t num_rows = static_cast<uint32_t>(num_rows64);
    uint32_t chunks16 = (num_rows + 15u) / 16u;
    uint32_t grid = chunks16 < 40u ? chunks16 : 40u;
    uint32_t rpc = ((chunks16 + grid - 1u) / grid) * 16u;

    void* q_ptr = q.data_ptr();
    void* oq_ptr = out_q.data_ptr();
    void* os_ptr = out_s.data_ptr();
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("QuantizeIndexerQueryAscendC")
        .SetCustomHandler([dtype_id, stream, q_ptr, oq_ptr, os_ptr, num_rows, rpc, grid]() -> int {
            quantize_indexer_query_ascendc_impl(dtype_id, stream, q_ptr, oq_ptr, os_ptr, num_rows, rpc, grid);
            return 0;
        })
        .Run();
    return {out_q, out_s};
}

std::tuple<at::Tensor, at::Tensor> quantize_indexer_query_ascendc_meta(const at::Tensor& query)
{
    auto sizes = query.sizes();
    std::vector<int64_t> s_sizes(sizes.begin(), sizes.end() - 1);
    return {at::empty(sizes, query.options().dtype(at::kChar)),
            at::empty(s_sizes, query.options().dtype(at::kHalf))};
}

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("quantize_indexer_query_ascendc(Tensor query) -> (Tensor, Tensor)");
    ops.impl("quantize_indexer_query_ascendc", c10::DispatchKey::PrivateUse1, &quantize_indexer_query_ascendc);
    ops.impl("quantize_indexer_query_ascendc", c10::DispatchKey::Meta, &quantize_indexer_query_ascendc_meta);
}

}  // namespace
}  // namespace vllm_ascend
