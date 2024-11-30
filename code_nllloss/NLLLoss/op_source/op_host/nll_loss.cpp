#include "nll_loss_tiling.h"
#include "register/op_def_registry.h"
#include <string.h>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    NLLLossTilingData tiling;

    // 获取输入张量的形状
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    const gert::StorageShape* target_shape = context->GetInputShape(1);

    // 获取batch_size和class_num
    uint32_t dims = x_shape->GetStorageShape().GetDimNum();
    uint32_t batch_size = x_shape->GetStorageShape().GetDim(0);
    uint32_t class_num = x_shape->GetStorageShape().GetDim(1);
    tiling.set_batch_size(batch_size);
    tiling.set_class_num(class_num);

    // 计算total_size
    uint32_t total_size = 1;
    for (uint32_t i = 0; i < dims; ++i) {
        total_size *= x_shape->GetStorageShape().GetDim(i);
    }
    tiling.set_total_size(total_size);

    // 获取属性reduction和ignore_index
    const char* reduction = context->GetAttrs()->GetStr(0); // reduction
    int ignore_index = context->GetAttrs()->GetInt(1); // ignore_index
    tiling.set_ignore_index(ignore_index);

    // 确定mode
    int mode = 0; // 默认none
    if (strcmp(reduction, "mean") == 0) {
        mode = 1;
    } else if (strcmp(reduction, "sum") == 0) {
        mode = 2;
    } else {
        mode = 3; // none
    }
    tiling.set_mode(mode);

    // 设置tiling参数，假设每个batch处理一个tile
    uint32_t tile_num = batch_size;
    tiling.set_tile_num(tile_num);
    tiling.set_tile_size(class_num);
    tiling.set_last_tile_size(class_num); // 对于最后一个tile，大小相同

    // 设置计算使用的block数量，假设与tile_num一致
    context->SetBlockDim(tile_num);

    // 保存tiling数据
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 设置workspace大小（如果需要）
    size_t* workspace_sizes = context->GetWorkspaceSizes(1);
    workspace_sizes[0] = 0; // 本算子不需要额外workspace

    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    // 获取输入张量的形状
    const gert::Shape* x_shape = context->GetInputShape(0);
    const gert::Shape* target_shape = context->GetInputShape(1);

    // 根据reduction确定输出形状
    const char* reduction = context->GetAttrs()->GetStr(0); // reduction

    gert::Shape* y_shape = context->GetOutputShape(0);
    gert::Shape* total_weight_shape = context->GetOutputShape(1);

    if (strcmp(reduction, "none") == 0) {
        // 输出形状与target相同
        *y_shape = *target_shape;
    } else {
        // 输出为标量
        y_shape->SetDimNum(0);
    }

    // total_weight为标量
    total_weight_shape->SetDimNum(0);

    return GRAPH_SUCCESS;
}
}

// 请勿修改以下内容
namespace ops {
class NLLLoss : public OpDef {
public:
    explicit NLLLoss(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("total_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("reduction").AttrType(OPTIONAL).String("mean");
        this->Attr("ignore_index").AttrType(OPTIONAL).Int(-100);

        this->SetInferShape(ge::InferShape);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(NLLLoss);
}
