#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NLLLossTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, batch_size);       // 批大小 N
  TILING_DATA_FIELD_DEF(uint32_t, class_num);        // 类别数 C
  TILING_DATA_FIELD_DEF(uint32_t, total_size);       // x 的总元素数量
  TILING_DATA_FIELD_DEF(uint32_t, reduction);        // reduction 类型：0-none，1-mean，2-sum
  TILING_DATA_FIELD_DEF(int32_t, ignore_index);      // ignore_index 值
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NLLLoss, NLLLossTilingData)
}
