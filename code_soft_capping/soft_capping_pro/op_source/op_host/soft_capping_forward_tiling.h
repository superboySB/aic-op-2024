#ifndef SOFT_CAPPING_FORWARD_TILING_H
#define SOFT_CAPPING_FORWARD_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftCappingForwardTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftCappingForward, SoftCappingForwardTilingData)
}
#endif
