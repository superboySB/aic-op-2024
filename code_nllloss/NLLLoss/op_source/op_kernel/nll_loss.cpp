#include "kernel_operator.h" 

extern "C" __global__ __aicore__ void nll_loss(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR total_weight, GM_ADDR workspace, GM_ADDR tiling) {
    // 从 tiling 数据中获取相关信息
    GET_TILING_DATA(tiling_data, tiling);

    // 假设我们有一个 NLLLoss 核心的计算方法
    // 1. 读取输入数据
    float *x_ptr = reinterpret_cast<float*>(x);  // 对数概率
    int *target_ptr = reinterpret_cast<int*>(target);  // 真实标签
    float *weight_ptr = reinterpret_cast<float*>(weight);  // 权重

    // 2. 初始化输出
    float *y_ptr = reinterpret_cast<float*>(y);
    float *total_weight_ptr = reinterpret_cast<float*>(total_weight);
    
    // 3. 获取线程索引和处理逻辑
    int idx = THREAD_ID_1D;  // 假设是 1D 线程布局
    int num_classes = tiling_data.size;  // 可能是类别数
    
    // 计算负对数似然损失
    float loss = 0;
    int target_label = target_ptr[idx];
    if (target_label != -1) {  // 如果目标标签不是 ignore_index
        // 计算 log likelihood 损失
        loss = -x_ptr[idx * num_classes + target_label];  // x 为对数概率，取目标标签位置的值
        if (weight_ptr) {
            loss *= weight_ptr[target_label];  // 如果有权重，乘以权重
        }
    }
    
    y_ptr[idx] = loss;  // 将计算结果存储到输出
    atomicAdd(total_weight_ptr, 1);  // 累计权重
}
