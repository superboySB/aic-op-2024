# soft-capping前向算子开发赛题介绍

## 1. 介绍
logits soft-capping是一种在不进行直接截断的情况下，防止logits过度增长的方法。应用于大模型训练场景，如gemma2模型的训练。  
参考资料：https://amaarora.github.io/posts/2024-07-07%20Gemma.html#sec-logits  
Python构图参考：

```python
def soft_cap_logits(logits, soft_cap):
      scaled_logits = logits / soft_cap
      t = torch.tanh(scaled_logits)
      return soft_cap * t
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
|40*512 |float32 |
|256*512|float32 |
|512*1024|float32|
|2048*2048|float32|
|4096*4096|float32|

```bash
python3 gen_data.py
```
可以自己生成测试数据，如果已经生成过则没有必要再执行。

## 3. 目录
op_source是最关键的目录，也是你需要交付的产物。  
op_source/op_host/soft_capping_forward.cpp 是算子定义文件。
op_source/op_host/soft_capping_forward_tiling.h 是算子tiling结构体定义文件。  
你可以修改tiling结构体和tiling_func，但是不要修改算子定义！

op_source/op_kernel/soft_capping_forward.cpp
是算子核函数代码，是你最需要修改的内容。

AclNNInvocation 是aclnn的验证代码，请不要修改。

case是验证用二进制数据，请不要修改。

prof_output是msprof的产物。

## 4. 最终交付物
将op_source生成一个zip包。
里面务必包含op_host和op_kernel下的.cpp和.h文件

最终检测时，不会读取多余的代码文件。  
有效文件只有  
op_source/op_host/soft_capping_forward_tiling.h  
op_source/op_host/soft_capping_forward.cpp  
op_source/op_kernel/soft_capping_forward.cpp  

zip包名称应该指定的特殊名称，届时联系举办方知悉。
