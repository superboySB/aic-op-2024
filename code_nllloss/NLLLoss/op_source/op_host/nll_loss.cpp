#include "nll_loss_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    NLLLossTilingData tiling;

    // 获取输入张量的形状
    const gert::StorageShape* x_shape_ptr = context->GetInputShape(0);
    const gert::StorageShape& x_shape = x_shape_ptr->GetStorageShape();

    // 获取属性 reduction 和 ignore_index
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const std::string* reduction_ptr = attrs->GetAttrPointer<std::string>(0);
    const int32_t* ignore_index_ptr = attrs->GetAttrPointer<int32_t>(1);

    // 设置 tiling 数据
    uint32_t batch_size = x_shape.GetDim(0);
    uint32_t class_num = x_shape.GetDim(1);
    uint32_t total_size = x_shape.GetShapeSize();

    tiling.set_batch_size(batch_size);
    tiling.set_class_num(class_num);
    tiling.set_total_size(total_size);

    // 设置 reduction 类型
    uint32_t reduction = 1; // 默认 mean
    if (*reduction_ptr == "none") {
        reduction = 0;
    } else if (*reduction_ptr == "sum") {
        reduction = 2;
    }
    tiling.set_reduction(reduction);
    tiling.set_ignore_index(*ignore_index_ptr);

    // 设置计算所需的 block 数量
    context->SetBlockDim(8); // 可以根据需要调整

    // 保存 tiling 数据
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    const gert::Shape* target_shape = context->GetInputShape(1);
    gert::Shape* y_shape = context->GetOutputShape(0);
    gert::Shape* total_weight_shape = context->GetOutputShape(1);

    // 获取属性 reduction
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const std::string* reduction_ptr = attrs->GetAttrPointer<std::string>(0);

    // 根据 reduction 设置输出形状
    if (*reduction_ptr == "none") {
        // 输出形状与 target 形状一致
        *y_shape = *target_shape;
    } else {
        // 输出为标量
        y_shape->Clear();
        total_weight_shape->Clear();
    }

    // total_weight 始终为标量
    total_weight_shape->Clear();

    return GRAPH_SUCCESS;
}
}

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
