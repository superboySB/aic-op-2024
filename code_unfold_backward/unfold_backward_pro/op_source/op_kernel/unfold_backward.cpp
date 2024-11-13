#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <class T>
class UnfoldBackward
{
public:
    __aicore__ inline UnfoldBackward() {}

    __aicore__ inline void Init(GM_ADDR grad_in, GM_ADDR idx_dim, GM_ADDR nelems,
                                GM_ADDR offset_grad_in, GM_ADDR offset_idx_dim, GM_ADDR offset_grad_out,
                                GM_ADDR grad_out,
                                int64_t numel_in, int64_t numel_idx_dim, int64_t numel_nelems, int64_t numel_out,
                                int64_t size, int64_t step,
                                int64_t grad_in_dim_stride,
                                int64_t grad_in_last_dim_stride,
                                int64_t grad_in_dim_size,
                                int64_t grad_out_dim_stride,
                                int64_t stride0,
                                int64_t stride1,
                                int64_t stride2)
    {
        this->numel_in = numel_in;
        this->numel_idx_dim = numel_idx_dim;
        this->numel_nelems = numel_nelems;
        this->numel_out = numel_out;
        this->size = size;
        this->step = step;
        this->grad_in_dim_stride = grad_in_dim_stride;
        this->grad_in_last_dim_stride = grad_in_last_dim_stride;
        this->grad_in_dim_size = grad_in_dim_size;
        this->grad_out_dim_stride = grad_out_dim_stride;
        this->gmGradIn.SetGlobalBuffer((__gm__ T *)grad_in, this->numel_in * sizeof(T));
        this->gmIdxDim.SetGlobalBuffer((__gm__ int64_t *)idx_dim, this->numel_idx_dim * sizeof(int64_t));
        this->gmNElems.SetGlobalBuffer((__gm__ int64_t *)nelems, this->numel_nelems * sizeof(int64_t));
        this->gm_offset_grad_in.SetGlobalBuffer((__gm__ int64_t *)offset_grad_in, this->numel_nelems * sizeof(int64_t));
        this->gm_offset_idx_dim.SetGlobalBuffer((__gm__ int64_t *)offset_idx_dim, this->numel_nelems * sizeof(int64_t));
        this->gm_offset_grad_out.SetGlobalBuffer((__gm__ int64_t *)offset_grad_out, this->numel_nelems * sizeof(int64_t));

        this->gmGradOut.SetGlobalBuffer((__gm__ T *)grad_out, this->numel_out * sizeof(T));
        this->strides[0] = stride0;
        this->strides[1] = stride1;
        this->strides[2] = stride2;
    }

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int index)
    {
    }
    __aicore__ inline void Compute(int index)
    {
    }
    __aicore__ inline void CopyOut(int index)
    {
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<T> gmGradIn;
    GlobalTensor<int64_t> gmIdxDim;
    GlobalTensor<int64_t> gmNElems;
    GlobalTensor<int64_t> gm_offset_grad_in;
    GlobalTensor<int64_t> gm_offset_idx_dim;
    GlobalTensor<int64_t> gm_offset_grad_out;
    GlobalTensor<T> gmGradOut;
    int64_t numel_in = 0;
    int64_t numel_idx_dim = 0;
    int64_t numel_nelems = 0;
    int64_t numel_out = 0;
    int64_t size = 0;
    int64_t step = 0;
    int64_t grad_in_dim_stride = 0;
    int64_t grad_in_last_dim_stride = 0;
    int64_t grad_in_dim_size = 0;
    int64_t grad_out_dim_stride = 0;
    int64_t strides[3]{};
};

template <class T>
__aicore__ inline void UnfoldBackward<T>::Process()
{
    // __gm__ char *grad_out_ptr = (__gm__ char *)this->gmGradOut.GetPhyAddr();
    // __gm__ char *grad_in_ptr = (__gm__ char *)this->gmGradIn.GetPhyAddr();
    // __gm__ char *idx_dim_ptr = (__gm__ char *)this->gmIdxDim.GetPhyAddr();
    for (int n = 0; n < this->numel_nelems; n++)
    {
        int64_t out_index = this->gm_offset_grad_out.GetValue(n);
        int64_t in_index = this->gm_offset_grad_in.GetValue(n);
        int64_t idx_dim_index = this->gm_offset_idx_dim.GetValue(n);
        for (int i = 0; i < this->gmNElems.GetValue(n); i++)
        {
            // __gm__ T *grad_out_data = (__gm__ T *)grad_out_ptr;
            // __gm__ T *grad_in_data = (__gm__ T *)grad_in_data;

            // auto idx_dim = *reinterpret_cast<__gm__ int64_t *>(idx_dim_ptr);
            auto idx_dim = this->gmIdxDim.GetValue(idx_dim_index);

            // left_fold potentially intersecting with idx_dim
            // is either (idx_dim - size) / step or the next integer.
            int64_t left_fold_idx = (idx_dim > size) ? (idx_dim - size) / step : 0;
            if (!(left_fold_idx * step <= idx_dim && idx_dim < left_fold_idx * step + size))
            {
                ++left_fold_idx;
            }

            auto right_fold_idx = idx_dim / step;
            right_fold_idx = (right_fold_idx >= grad_in_dim_size)
                                 ? (grad_in_dim_size - 1)
                                 : right_fold_idx;

            T temp{};
            for (auto fold_idx = left_fold_idx; fold_idx <= right_fold_idx; ++fold_idx)
            {
                auto idx_last_dim = idx_dim - fold_idx * step;
                // *grad_out_data += grad_in_data[fold_idx * grad_in_dim_stride + idx_last_dim * grad_in_last_dim_stride];
                temp += this->gmGradIn.GetValue(in_index + fold_idx * grad_in_dim_stride + idx_last_dim * grad_in_last_dim_stride);
            }
            this->gmGradOut.SetValue(out_index, temp);
            // grad_out_ptr += strides[0];
            // grad_in_ptr += strides[1];
            // idx_dim_ptr += strides[2];
            out_index += strides[0] / sizeof(T);
            in_index += strides[1] / sizeof(T);
            idx_dim_index += strides[2] / sizeof(int64_t);
        }
    }
}

template <>
__aicore__ inline void UnfoldBackward<half>::Process()
{
    for (int n = 0; n < this->numel_nelems; n++)
    {
        int64_t out_index = this->gm_offset_grad_out.GetValue(n);
        int64_t in_index = this->gm_offset_grad_in.GetValue(n);
        int64_t idx_dim_index = this->gm_offset_idx_dim.GetValue(n);
        for (int i = 0; i < this->gmNElems.GetValue(n); i++)
        {
            // __gm__ T *grad_out_data = (__gm__ T *)grad_out_ptr;
            // __gm__ T *grad_in_data = (__gm__ T *)grad_in_data;

            // auto idx_dim = *reinterpret_cast<__gm__ int64_t *>(idx_dim_ptr);
            auto idx_dim = this->gmIdxDim.GetValue(idx_dim_index);

            // left_fold potentially intersecting with idx_dim
            // is either (idx_dim - size) / step or the next integer.
            int64_t left_fold_idx = (idx_dim > size) ? (idx_dim - size) / step : 0;
            if (!(left_fold_idx * step <= idx_dim && idx_dim < left_fold_idx * step + size))
            {
                ++left_fold_idx;
            }

            auto right_fold_idx = idx_dim / step;
            right_fold_idx = (right_fold_idx >= grad_in_dim_size)
                                 ? (grad_in_dim_size - 1)
                                 : right_fold_idx;

            float temp{};
            for (auto fold_idx = left_fold_idx; fold_idx <= right_fold_idx; ++fold_idx)
            {
                auto idx_last_dim = idx_dim - fold_idx * step;
                // *grad_out_data += grad_in_data[fold_idx * grad_in_dim_stride + idx_last_dim * grad_in_last_dim_stride];
                temp += (float)this->gmGradIn.GetValue(in_index + fold_idx * grad_in_dim_stride + idx_last_dim * grad_in_last_dim_stride);
            }
            this->gmGradOut.SetValue(out_index, (half)temp);
            // grad_out_ptr += strides[0];
            // grad_in_ptr += strides[1];
            // idx_dim_ptr += strides[2];
            out_index += strides[0] / sizeof(half);
            in_index += strides[1] / sizeof(half);
            idx_dim_index += strides[2] / sizeof(int64_t);
        }
    }
}

extern "C" __global__ __aicore__ void unfold_backward(GM_ADDR grad_in, GM_ADDR idx_dim,
                                                      GM_ADDR nelems,
                                                      GM_ADDR offset_grad_in, GM_ADDR offset_idx_dim, GM_ADDR offset_grad_out,
                                                      GM_ADDR grad_out, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    UnfoldBackward<DTYPE_GRAD_IN> op;
    op.Init(grad_in, idx_dim, nelems, offset_grad_in, offset_idx_dim, offset_grad_out, grad_out,
            tiling_data.numel_in,
            tiling_data.numel_idx_dim,
            tiling_data.numel_nelems,
            tiling_data.numel_out,
            tiling_data.size,
            tiling_data.step,
            tiling_data.grad_in_dim_stride,
            tiling_data.grad_in_last_dim_stride,
            tiling_data.grad_in_dim_size,
            tiling_data.grad_out_dim_stride,
            tiling_data.stride0,
            tiling_data.stride1,
            tiling_data.stride2);
    op.Process();
}