// add_layer_norm_custom_tiling.h
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddLayerNormCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, rowNum);     // 小块核行数
  TILING_DATA_FIELD_DEF(uint32_t, rowNumSp);   // 大块核行数 = rowNum+1
  TILING_DATA_FIELD_DEF(uint32_t, rowLength);  // 每行长度
  TILING_DATA_FIELD_DEF(uint32_t, blockPivot); // 大块核心数量
  TILING_DATA_FIELD_DEF(uint32_t, tileLoop);   // 核内分块 每块 行数
  TILING_DATA_FIELD_DEF(uint32_t, tileLength); // 核内分块 每块 数据总 长度
  TILING_DATA_FIELD_DEF(uint32_t, loopCount);  // 核内分块 次数
  TILING_DATA_FIELD_DEF(float, factor); // 列数倒数 // 算子参数
  TILING_DATA_FIELD_DEF(float, mfactor);// 负 列数倒数
  TILING_DATA_FIELD_DEF(float, eps);    // epsilon
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddLayerNormCustom, AddLayerNormCustomTilingData)
}

