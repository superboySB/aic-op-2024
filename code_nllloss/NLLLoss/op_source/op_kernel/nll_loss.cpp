#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void nll_loss(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR total_weight, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);

    // 获取 tiling 数据
    uint32_t batch_size = tiling_data.batch_size();
    uint32_t class_num = tiling_data.class_num();
    uint32_t reduction = tiling_data.reduction();
    int32_t ignore_index = tiling_data.ignore_index();

    // 定义全局张量
    GlobalTensor<half> xGm((__gm__ half*)x, batch_size * class_num);
    GlobalTensor<int32_t> targetGm((__gm__ int32_t*)target, batch_size);
    GlobalTensor<half> weightGm((__gm__ half*)weight, class_num);

    // 输出张量
    GlobalTensor<half> yGm((__gm__ half*)y, batch_size);
    GlobalTensor<half> totalWeightGm((__gm__ half*)total_weight, 1);

    // 定义局部张量
    LocalTensor<half> xLocal(class_num);
    LocalTensor<int32_t> targetLocal(1);
    LocalTensor<half> weightLocal(class_num);
    LocalTensor<half> lossLocal(1);
    LocalTensor<half> totalWeightLocal(1);

    // 初始化 total_weight
    totalWeightLocal.SetValue(0, 0.0f);

    // 复制 weight 到本地
    DataCopy(weightLocal, weightGm, class_num);

    // 遍历批次
    for (uint32_t i = 0; i < batch_size; ++i) {
        // 复制 x[i] 到本地
        DataCopy(xLocal, xGm[i * class_num], class_num);

        // 复制 target[i] 到本地
        DataCopy(targetLocal, targetGm[i], 1);

        int32_t cur_target = targetLocal.GetValue(0);

        // 判断是否忽略
        if (cur_target == ignore_index) {
            // 设置 loss 为 0
            lossLocal.SetValue(0, 0.0f);
        } else {
            // 获取对应的 x 和 weight
            half x_val = xLocal.GetValue(cur_target);
            half weight_val = weightLocal.GetValue(cur_target);

            // 计算损失
            half loss = -x_val * weight_val;

            // 累加 total_weight
            totalWeightLocal.SetValue(0, totalWeightLocal.GetValue(0) + weight_val);

            // 保存损失
            lossLocal.SetValue(0, loss);
        }

        // 如果 reduction 为 none，保存到 yGm
        if (reduction == 0) {
            DataCopy(yGm[i], lossLocal, 1);
        }
    }

    // 如果 reduction 为 sum 或 mean，需要计算总的损失
    if (reduction == 1 || reduction == 2) {
        half total_loss = 0.0f;
        for (uint32_t i = 0; i < batch_size; ++i) {
            if (reduction == 0) {
                continue; // 已经处理
            } else if (reduction == 1 || reduction == 2) {
                LocalTensor<half> lossVal(1);
                DataCopy(lossVal, yGm[i], 1);
                total_loss += lossVal.GetValue(0);
            }
        }

        if (reduction == 1) {
            // mean
            if (totalWeightLocal.GetValue(0) > 0) {
                total_loss = total_loss / totalWeightLocal.GetValue(0);
            } else {
                total_loss = 0.0f;
            }
        }

        // 保存总的损失到 yGm[0]
        yGm.SetGlobalBuffer((__gm__ half*)y, 1);
        yGm.SetValue(0, total_loss);
    }

    // 保存 total_weight
    DataCopy(totalWeightGm, totalWeightLocal, 1);
}
