
#include "unfold_backward_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  UnfoldBackwardTilingData tiling;
  const gert::StorageShape* x1_shape = context->GetInputShape(0);
  int64_t data_sz = x1_shape->GetStorageShape().GetShapeSize();
  tiling.set_numel_in(data_sz);
  tiling.set_numel_idx_dim(context->GetInputShape(1)->GetStorageShape().GetShapeSize());
  tiling.set_numel_nelems(context->GetInputShape(2)->GetStorageShape().GetShapeSize());
  tiling.set_numel_out(context->GetOutputShape(0)->GetStorageShape().GetShapeSize());
  tiling.set_size(*context->GetAttrs()->GetInt(0));
  tiling.set_step(*context->GetAttrs()->GetInt(1));
  tiling.set_grad_in_dim_stride(*context->GetAttrs()->GetInt(2));
  tiling.set_grad_in_last_dim_stride(*context->GetAttrs()->GetInt(3));
  tiling.set_grad_in_dim_size(*context->GetAttrs()->GetInt(4));
  tiling.set_grad_out_dim_stride(*context->GetAttrs()->GetInt(5));
  tiling.set_stride0(*context->GetAttrs()->GetInt(6));
  tiling.set_stride1(*context->GetAttrs()->GetInt(7));
  tiling.set_stride2(*context->GetAttrs()->GetInt(8));

  context->SetBlockDim(1);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    // *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
}


namespace ops {
class UnfoldBackward : public OpDef {
public:
    explicit UnfoldBackward(const char* name) : OpDef(name)
    {
        this->Input("grad_in")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("idx_dim")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("nelems")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("offset_grad_in")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("offset_idx_dim")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("offset_grad_out")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("grad_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Attr("size").AttrType(REQUIRED).Int(0);
        this->Attr("step").AttrType(REQUIRED).Int(0);
        this->Attr("grad_in_dim_stride").AttrType(REQUIRED).Int(0);
        this->Attr("grad_in_last_dim_stride").AttrType(REQUIRED).Int(0);
        this->Attr("grad_in_dim_size").AttrType(REQUIRED).Int(0);
        this->Attr("grad_out_dim_stride").AttrType(REQUIRED).Int(0);
        this->Attr("stride0").AttrType(REQUIRED).Int(0);
        this->Attr("stride1").AttrType(REQUIRED).Int(0);
        this->Attr("stride2").AttrType(REQUIRED).Int(0);


        this->SetInferShape(ge::InferShape);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(UnfoldBackward);
}
