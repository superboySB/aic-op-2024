# add_layer_norm算子开发赛题介绍

## 1. 介绍
考核融合算子编程  
LayerNorm与RmsNorm算子是大模型常用的归一化操作， RmsNorm相比LayerNorm算子，去掉了减去均值的部分。
AddLayerNorm算子将LayerNorm前的Add算子融合起来，减少搬入搬出操作，提速大模型执行速度。
Python构图参考：
```python
torch.nn.LayerNorm(shape)(x1 + x2)
```

## 2. 工程介绍
一键编译
```bash
bash build.sh
```
会安装在$ASCEND_OPP_PATH/vendors/custom_soft_capping_forward/

一键评分
```bash
bash check_case.sh
```
只有在全部编译通过并且计算结果正确才有得分。

一共测试5个case。
|Shape|DType|
| -------- | -------- |
|1024, 1024|float32|
|2048, 1024|float32|
|16384, 1024|float32|
|2048, 1024|float16|
|16384, 1024|float16|

```bash
python3 gen_case_data.py
```
可以自己生成测试数据，如果已经生成过则没有必要再执行。

## 3. 目录
op_source是最关键的目录，也是你需要交付的产物。  
op_source/op_host/add_layer_norm_custom.cpp 是算子定义文件。
op_source/op_host/add_layer_norm_custom_tiling.h 是算子tiling结构体定义文件。  
你可以修改tiling结构体和tiling_func，但是不要修改算子定义！

op_source/op_kernel/add_layer_norm_custom.cpp
是算子核函数代码，是你最需要修改的内容。

AclNNInvocation 是aclnn的验证代码，请不要修改。

case是验证用二进制数据，请不要修改。

prof_output是msprof的产物。

## 4. 最终交付物
将op_source生成一个zip包。
里面务必包含op_host和op_kernel下的.cpp和.h文件

最终检测时，不会读取多余的代码文件。  
有效文件只有  
op_source/op_host/add_layer_norm_custom_tiling.h  
op_source/op_host/add_layer_norm_custom.cpp  
op_source/op_kernel/add_layer_norm_custom.cpp  

zip包名称应该指定的特殊名称，届时联系举办方知悉。
