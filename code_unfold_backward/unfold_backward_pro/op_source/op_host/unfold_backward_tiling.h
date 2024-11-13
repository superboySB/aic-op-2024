
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(UnfoldBackwardTilingData)
  TILING_DATA_FIELD_DEF(int64_t, numel_in);
  TILING_DATA_FIELD_DEF(int64_t, numel_idx_dim);
  TILING_DATA_FIELD_DEF(int64_t, numel_nelems);
  TILING_DATA_FIELD_DEF(int64_t, numel_out);
  TILING_DATA_FIELD_DEF(int64_t, size);
  TILING_DATA_FIELD_DEF(int64_t, step);
  TILING_DATA_FIELD_DEF(int64_t, grad_in_dim_stride);
  TILING_DATA_FIELD_DEF(int64_t, grad_in_last_dim_stride);
  TILING_DATA_FIELD_DEF(int64_t, grad_in_dim_size);
  TILING_DATA_FIELD_DEF(int64_t, grad_out_dim_stride);
  TILING_DATA_FIELD_DEF(int64_t, stride0);
  TILING_DATA_FIELD_DEF(int64_t, stride1);
  TILING_DATA_FIELD_DEF(int64_t, stride2);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(UnfoldBackward, UnfoldBackwardTilingData)
}
