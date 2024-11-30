# aic-op-2024
“天翼云息壤杯”高校AI大赛 BIT-LINC队伍方案

目前主要参与的是`NLLLoss`赛道，代码主要在`code_nllloss`。考虑到一些license限制，我们在正赛阶段会搬到[gitee](https://gitee.com/superboySB/aic-op-2024)上做后续开发吧

## 学习计划
### 第一步
先学习torch的相关算子源码
```sh
git config --global http.postBuffer 5242880000

git clone --depth=1 --recursive https://github.com/superboySB/pytorch

cd pytorch
```
然后用vscode使用官方devcontainer的[教程](https://github.com/pytorch/pytorch/blob/main/.devcontainer/README.md)即可
```sh
python setup.py develop
```

### 第二步
看一下torch的优化，都在什么地方被抄到ascend的，可能这里有：https://gitee.com/ascend/samples

### 第三步
开始魔改，这里先让GPT写了一波

## 其它学习资料
根据[比赛地址](https://aic.modelers.cn/vse/aic-op?type=entry&t_id=21)提示，有一些相关链接可以先学：

### Ascend 提供了一些实现好的算子的开发示例
https://gitee.com/ascend/samples
https://gitee.com/ascend/samples/tree/master/operator/ascendc
https://gitee.com/ascend/samples/tree/cff44e32dad2f251bc5e1369f481ba5eb78fa22d/operator_contrib/MseLossSample/FrameworkLaunch/MseLoss

### NLLLossGrad 算子优化
https://aic.modelers.cn/vse/aic-op

### NLLLoss 算子优化：
https://pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html

### Logits Soft-Capping 算子开发：
https://amaarora.github.io/posts/2024-07-07%20Gemma.html#sec-logits

### UnfoldBackward 算子开发：
https://pytorch.org/docs/stable/generated/torch.Tensor.unfold.html

### AddLayerNorm 算子开发
https://aic.modelers.cn/vse/aic-op
