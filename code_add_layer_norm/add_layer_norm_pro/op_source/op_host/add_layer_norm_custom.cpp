// add_layer_norm_custom.cpp
#include "add_layer_norm_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <iostream>
constexpr int32_t BUFFER_NUM = 1;
namespace optiling {
//const uint32_t BLOCK_DIM = 48; // 48核 需要自适应

static ge::graphStatus TilingFunc(gert::TilingContext* context) {

  AddLayerNormCustomTilingData tiling;
  const gert::StorageShape* x1_shape = context->GetInputShape(0);
  const gert::Shape shape = x1_shape->GetStorageShape();
  const gert::StorageShape* x2_shape = context->GetInputShape(1);
  const gert::Shape shape2 = x2_shape->GetStorageShape();
  // 维度校验
  if ((shape.GetDimNum() != 2) || (shape2.GetDimNum() != 2)) {
    printf("input data dim error, only support 2 dims");
    return ge::GRAPH_FAILED;
  }
  if ((shape.GetDim(0) != shape2.GetDim(0)) || (shape.GetDim(1) != shape2.GetDim(1))) {
    printf("input data shape error.");
    return ge::GRAPH_FAILED;
  }
  // 数据类型校验
  auto x1_dtype = context->GetInputDesc(0)->GetDataType();
  auto x2_dtype = context->GetInputDesc(1)->GetDataType();
  if (((x1_dtype != ge::DT_FLOAT) && (x2_dtype != ge::DT_FLOAT)) &&
      ((x1_dtype != ge::DT_FLOAT16) && (x2_dtype != ge::DT_FLOAT16))) {
    // 支持 DT_FLOAT 和 DT_FLOAT16
    printf("input type error, only support float or float16.");
    return ge::GRAPH_FAILED;
  }

  auto rowNum = shape.GetDim(0); // 矩阵总行数
  auto colNum = shape.GetDim(1); // 每行数据量
  // 核数 自适应
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  auto aivNum = ascendcPlatform.GetCoreNumAiv();
  uint32_t BLOCK_DIM = std::min((int)rowNum, (int)aivNum);

  auto coreRowNum = rowNum / BLOCK_DIM; // 单核 总 行数

  const float* epsilonAttr = context->GetAttrs()->GetAttrPointer<float>(0);
  tiling.set_eps(*epsilonAttr);
  // 核间分块
  tiling.set_rowNum(coreRowNum);// 小块 行数
  tiling.set_rowNumSp(coreRowNum + 1); // 大块行数
  tiling.set_rowLength(colNum);// 每行长度
  tiling.set_blockPivot(rowNum - coreRowNum * BLOCK_DIM);// 大核数量，余数行分配到大核上

  uint64_t ub_size; // 192kb = 192*1024byte
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);

  // 核内分块 自适应
  //uint32_t tileLoop = 18;// 每块长度，应该按照ub尺寸和每行数据量计算一次可以计算多少行
  uint32_t SIZE_OF_DT = 2;
  if (x1_dtype == ge::DataType::DT_FLOAT) SIZE_OF_DT = 4;

  uint32_t tileLoop = (uint32_t)(ub_size / colNum / BUFFER_NUM / SIZE_OF_DT / 3);

  tiling.set_tileLoop(tileLoop);// 核类单次单块计算 行数
  tiling.set_tileLength(tileLoop * colNum);  // 核类单次单块计算数据量
  tiling.set_loopCount(coreRowNum / tileLoop); // 核内需要循环执行次数，尾块单独执行下
  tiling.set_factor(1.0f / colNum);   // 列数倒数
  tiling.set_mfactor(-1.0f / colNum); // 负 列数倒数

  context->SetBlockDim(BLOCK_DIM);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  // context->SetTilingKey(1);
  //printf("=========core_num: %d tile_loop:%d \n", BLOCK_DIM, tileLoop);
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
  const gert::Shape* x1_shape = context->GetInputShape(0);
  gert::Shape* y_shape = context->GetOutputShape(0);
  *y_shape = *x1_shape;
  return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddLayerNormCustom : public OpDef {
 public:
  explicit AddLayerNormCustom(const char* name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("gamma")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("beta")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("res_out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-05);

    this->SetInferShape(ge::InferShape);

    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend910b");
  }
};

OP_ADD(AddLayerNormCustom);
}  // namespace ops
