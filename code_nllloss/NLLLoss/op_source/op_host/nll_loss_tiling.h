#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NLLLossTilingData)
    TILING_DATA_FIELD_DEF(int, mode);
    TILING_DATA_FIELD_DEF(int, ignore_index);
    TILING_DATA_FIELD_DEF(uint32_t, batch_size);
    TILING_DATA_FIELD_DEF(uint32_t, class_num);
    TILING_DATA_FIELD_DEF(uint32_t, total_size);
    TILING_DATA_FIELD_DEF(uint32_t, tile_num);
    TILING_DATA_FIELD_DEF(uint32_t, tile_size);
    TILING_DATA_FIELD_DEF(uint32_t, last_tile_size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NLLLoss, NLLLossTilingData)
}
