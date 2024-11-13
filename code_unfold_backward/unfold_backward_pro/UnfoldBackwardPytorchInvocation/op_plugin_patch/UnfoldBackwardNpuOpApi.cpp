#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

#include <ATen/native/NonEmptyUtils.h>

#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

inline bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr) {
        printf("Write file failed. buffer is nullptr\n");
        return false;
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        printf("Open file failed. path = %s\n", filePath.c_str());
        return false;
    }

    auto writeSize = write(fd, buffer, size);
    (void) close(fd);
    if (writeSize != size) {
        printf("Write file Failed.\n");
        return false;
    }

    return true;
}

namespace op_api
{
using npu_preparation = at_npu::native::OpPreparation;

static C10_UNUSED at::TensorIterator _make_unfold_backward_iter_over_grad_out(
  at::Tensor& grad_out,
  const at::Tensor& grad_in,
  int64_t dim,
  int64_t size,
  int64_t step
) {
  dim = c10::maybe_wrap_dim(dim, grad_out.dim());
  // last dim stores the folds

  auto grad_out_dim_size = at::native::ensure_nonempty_size(grad_out, dim);
  auto grad_in_dim_size = at::native::ensure_nonempty_size(grad_in, dim);
  // dictates the number of elements to iterate over
  // in dimension `dim`
  auto iter_dim_size = std::min(
    grad_out_dim_size,
    (grad_in_dim_size - 1) * step + size
  );

  /* prepare grad_out for TensorIterator { */
  auto grad_out_strides = at::native::ensure_nonempty_vec(grad_out.strides().vec());
  auto grad_out_sizes = at::native::ensure_nonempty_vec(grad_out.sizes().vec());
  grad_out_sizes[dim] = iter_dim_size;
  auto grad_out_restrided = grad_out.as_strided(
    grad_out_sizes, grad_out_strides
  );
  /* } */

  /* prepare grad_in for TensorIterator { */
  auto grad_in_strides = at::native::ensure_nonempty_vec(grad_in.strides().vec());
  auto grad_in_sizes = at::native::ensure_nonempty_vec(grad_in.sizes().vec());

  // set strides for dim to 0
  // and size to 1 because
  // this dimension is indexed inside the kernel
  grad_in_strides[dim] = 0;
  grad_in_sizes[dim] = 1;

  grad_in_strides.pop_back();
  grad_in_sizes.pop_back();

  auto grad_in_restrided = grad_in.squeeze(-1).as_strided(
    grad_in_sizes, grad_in_strides
  );
  /* } */

  // During the TensorIterator iteration we have to know
  // i_dim in grad_out[i_1,...,i_dim,...i_n],
  // idx_dim stores this information
  /* prepare idx_dim for TensorIterator { */
  auto idx_dim = at::arange(
    0, iter_dim_size, grad_in.options().dtype(at::kLong)
  );

  auto grad_out_dim = at::native::ensure_nonempty_dim(grad_out.dim());

  auto idx_dim_strides = std::vector<int64_t>(grad_out_dim, 0);
  auto idx_dim_sizes = std::vector<int64_t>(grad_out_dim, 1);

  idx_dim_strides[dim] = 1;
  idx_dim_sizes[dim] = iter_dim_size;

  // idx_dim size will broadcast over determined by grad_out sizes in TensorIterator
  auto idx_dim_restrided = idx_dim.as_strided(idx_dim_sizes, idx_dim_strides);
  /* } */

  auto iter = at::TensorIteratorConfig()
    .set_check_mem_overlap(false)
    .check_all_same_dtype(false)
    .resize_outputs(false)
    .add_owned_output(grad_out_restrided)
    .add_owned_input(grad_in_restrided)
    .add_owned_input(idx_dim_restrided)
    .build();

  return iter;
}

template <typename scalar_t>
void _unfold_backward_internal_kernel(
  const at::Tensor& grad_in,
  at::TensorIterator& iter,
  int64_t size,
  int64_t step,
  int64_t grad_in_dim_stride,
  int64_t grad_in_last_dim_stride,
  int64_t grad_in_dim_size,
  int64_t grad_out_dim_stride
) {
  if (iter.numel() == 0) {
    return;
  }

  char* __restrict__ grad_out_ptr = reinterpret_cast<char*>(iter.data_ptr(0));
  char* __restrict__ grad_in_ptr = reinterpret_cast<char*>(iter.data_ptr(1));
  char* __restrict__ idx_dim_ptr = reinterpret_cast<char*>(iter.data_ptr(2));

  std::vector<int64_t> strides_loop(3);
  std::vector<int64_t> nelemsVector{};

  std::vector<int64_t> offset_grad_in{};
  std::vector<int64_t> offset_grad_out{};
  std::vector<int64_t> offset_idx_dim{};
  int i = 0;
  
  auto loop = [&](char** data, const int64_t* strides, int64_t nelems) {
    strides_loop[0] = strides[0];
    strides_loop[1] = strides[1];
    strides_loop[2] = strides[2];
    nelemsVector.push_back(nelems);
    offset_grad_out.push_back((int64_t)(data[0] - grad_out_ptr) / sizeof(scalar_t));
    offset_grad_in.push_back((int64_t)(data[1] - grad_in_ptr) / sizeof(scalar_t));
    offset_idx_dim.push_back((int64_t)(data[2] - idx_dim_ptr) / sizeof(int64_t));
  };

  iter.for_each(loop);
  auto nelemsTensor = at::zeros({nelemsVector.size()}, iter.input(1).options());
  auto offset_grad_in_Tensor = at::zeros({offset_grad_in.size()}, iter.input(1).options());
  auto offset_idx_dim_Tensor = at::zeros({offset_idx_dim.size()}, iter.input(1).options());
  auto offset_grad_out_Tensor = at::zeros({offset_grad_out.size()}, iter.input(1).options());
  for (int i = 0; i < nelemsVector.size(); i++) {
    nelemsTensor[i] = nelemsVector[i];
    offset_grad_in_Tensor[i] = offset_grad_in[i];
    offset_idx_dim_Tensor[i] = offset_idx_dim[i];
    offset_grad_out_Tensor[i] = offset_grad_out[i];
  }

  EXEC_NPU_CMD(aclnnUnfoldBackward, grad_in, iter.input(1), nelemsTensor,
      offset_grad_in_Tensor, offset_idx_dim_Tensor, offset_grad_out_Tensor,
      size, step, grad_in_dim_stride, grad_in_last_dim_stride,
      grad_in_dim_size, grad_out_dim_stride,
      strides_loop[0], strides_loop[1], strides_loop[2],
      iter.output(0));

  // aclrtSynchronizeDevice();
  // static int s_i = 1;
  // WriteFile(std::string("grad_in.bin.") + std::to_string(s_i), grad_in.to(c10::kCPU).data_ptr(), grad_in.nbytes());
  // WriteFile(std::string("idx_dim.bin.") + std::to_string(s_i), iter.input(1).to(c10::kCPU).data_ptr(), iter.input(1).nbytes());
  // WriteFile(std::string("nelemsTensor.bin.") + std::to_string(s_i), nelemsTensor.to(c10::kCPU).data_ptr(), nelemsTensor.nbytes());
  // WriteFile(std::string("offset_grad_in_Tensor.bin.") + std::to_string(s_i), offset_grad_in_Tensor.to(c10::kCPU).data_ptr(), offset_grad_in_Tensor.nbytes());
  // WriteFile(std::string("offset_idx_dim_Tensor.bin.") + std::to_string(s_i), offset_idx_dim_Tensor.to(c10::kCPU).data_ptr(), offset_idx_dim_Tensor.nbytes());
  // WriteFile(std::string("offset_grad_out_Tensor.bin.") + std::to_string(s_i), offset_grad_out_Tensor.to(c10::kCPU).data_ptr(), offset_grad_out_Tensor.nbytes());
  // WriteFile(std::string("grad_out.bin.") + std::to_string(s_i), iter.output(0).to(c10::kCPU).data_ptr(), iter.output(0).nbytes());
  // std::string param{};
  // param += std::to_string(grad_in.numel()) + " ";
  // param += std::to_string(iter.input(1).numel()) + " ";
  // param += std::to_string(nelemsTensor.numel()) + " ";
  // param += std::to_string(offset_grad_in_Tensor.numel()) + " ";
  // param += std::to_string(offset_idx_dim_Tensor.numel()) + " ";
  // param += std::to_string(offset_grad_out_Tensor.numel()) + " ";
  // param += std::to_string(iter.output(0).numel()) + " ";
  // param += std::to_string((int)grad_in.scalar_type()) + " ";
  // param += std::to_string(size) + " ";
  // param += std::to_string(step) + " ";
  // param += std::to_string(grad_in_dim_stride) + " ";
  // param += std::to_string(grad_in_last_dim_stride) + " ";
  // param += std::to_string(grad_in_dim_size) + " ";
  // param += std::to_string(grad_out_dim_stride) + " ";
  // param += std::to_string(strides_loop[0]) + " ";
  // param += std::to_string(strides_loop[1]) + " ";
  // param += std::to_string(strides_loop[2]) + " ";
  // WriteFile(std::string("param.bin.") + std::to_string(s_i), param.data(), param.size());
  // s_i++;

}

void unfold_backward_npu_kernel(
  at::Tensor& grad_out,
  const at::Tensor& grad_in,
  int64_t dim,
  int64_t size,
  int64_t step
) {
  dim = c10::maybe_wrap_dim(dim, grad_out.dim());
  // last dim stores the folds
  auto last_dim = c10::maybe_wrap_dim(-1, grad_in.dim());

  auto grad_in_dim_stride = at::native::ensure_nonempty_stride(grad_in, dim);
  auto grad_in_last_dim_stride = at::native::ensure_nonempty_stride(grad_in, last_dim);
  auto grad_in_dim_size = at::native::ensure_nonempty_size(grad_in, dim);

  auto grad_out_dim_stride = at::native::ensure_nonempty_stride(grad_out, dim);

  at::TensorIterator iter = _make_unfold_backward_iter_over_grad_out(
      grad_out, grad_in, dim, size, step);

  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
    at::ScalarType::Half, at::ScalarType::Bool, at::ScalarType::BFloat16,
    iter.dtype(),
    "unfold_backward_npu", [&] {
      _unfold_backward_internal_kernel<scalar_t>(
        grad_in,
        iter,
        size,
        step,
        grad_in_dim_stride,
        grad_in_last_dim_stride,
        grad_in_dim_size,
        grad_out_dim_stride
      );
    }
  );
}

at::Tensor unfold_backward(
    const at::Tensor &grad,
    c10::IntArrayRef input_sizes,
    int64_t dim,
    int64_t size,
    int64_t step)
{
    auto grad_input = at::zeros(input_sizes, grad.options());
    if (step >= size)
    {
        auto gI_unfolded = grad_input.unfold(dim, size, step);
        gI_unfolded.copy_(grad);
        return grad_input;
    }
    unfold_backward_npu_kernel(grad_input, grad, dim, size, step);
    return grad_input;
}

}