# NLLLossGrad算子开发赛题介绍

## 1. 介绍

这是NLLLossGrad的算子赛题。  

  

参考文档 https://pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html

本次参赛内容，不考察Pytorch的框架部分，框架代码已经给出参考，考察内容主要在kernel编程上，参赛者只需要专心完成NLLLossGrad_kernel中的NLLLossGrad_host分即可。  

## 2. 工程介绍

一键编译

```bash
bash build.sh
```

会安装在$ASCEND_OPP_PATH/vendors/nll_loss_grad/

一键评分

```bash
bash check_case.sh
```

只有在全部编译通过并且计算结果正确才有得分。

## 3. 目录

op_source是最关键的目录，也是你需要交付的产物。  
op_source/op_host/nll_loss_grad.cpp 是算子定义文件。
op_source/op_host/nll_loss_grad_tiling.h 是算子tiling结构体定义文件。  
你可以修改tiling结构体和tiling_func，但是不要修改算子定义！

op_source/op_kernel/nll_loss_grad.cpp
是算子核函数代码，是你最需要修改的内容。

NLLLossGradAclNNInvocation 是aclnn的验证代码，请不要修改。

case是验证用二进制数据，请不要修改。

prof_output是msprof的产物。


## 4. 最终交付物

将op_source生成一个zip包。
里面务必包含op_host和op_kernel下的.cpp和.h文件

最终检测时，不会读取多余的代码文件。  
有效文件只有  
op_source/op_host/nll_loss_grad_tiling.h  
op_source/op_host/nll_loss_grad.cpp  
op_source/op_kernel/nll_loss_grad.cpp  

zip包名称应该指定的特殊名称，届时联系举办方知悉。