#include "kernel_operator.h"
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2; // 启用双缓冲

// 假定DTYPE_X为输入、权重、输出的数据类型（float16/float32/bf16）
// 假定DTYPE_TARGET为target的数据类型（int32或int64）
// 在AICore中无法直接对half或bf16进行算术，需要先转换为float进行计算再转换回去
// 同时需要确保DataCopy的源和目的类型一致
// 不允许对TBuf使用SetValue，需要使用LocalTensor进行存储和操作

class KernelNLLLoss {
public:
    __aicore__ inline KernelNLLLoss() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR total_weight,
                                int mode, int ignore_index,
                                uint32_t batch_size, uint32_t class_num,
                                uint32_t tile_num, uint32_t tile_size,
                                uint32_t last_tile_size) {
        this->mode = mode;
        this->ignore_index = ignore_index;
        this->batch_size = batch_size;
        this->class_num = class_num;
        this->tile_num = tile_num;
        this->tile_size = tile_size;
        this->last_tile_size = last_tile_size;

        // 为了支持多种数据类型与算术操作，需要在运算时将half/bf16转为float计算
        // x,y,weight,total_weight根据场景可能为f16/f32/bf16，但最终计算时统一转换为float

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, batch_size * class_num);
        // 假定target最终用int32处理（若需int64需在输入侧确保或额外转换逻辑）
        // 如需int64支持，可根据实际输入类型进行动态Cast，这里仅做编译修正，假设int32
        GlobalTensor<int32_t> targetIntGm;  
        targetIntGm.SetGlobalBuffer((__gm__ int32_t*)target, batch_size);
        targetGmInt = targetIntGm;

        weightGm.SetGlobalBuffer((__gm__ DTYPE_X*)weight, class_num);
        yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y, batch_size);
        totalWeightGm.SetGlobalBuffer((__gm__ DTYPE_X*)total_weight, 1);

        // 初始化管道和缓冲区
        // inQueueIN中包含每个样本x的class_num个元素和1个int32的target
        pipe.InitBuffer(inQueueIN, BUFFER_NUM, class_num * sizeof(DTYPE_X) + sizeof(int32_t));
        pipe.InitBuffer(weightBuf, class_num * sizeof(DTYPE_X));
        pipe.InitBuffer(lossBuf, batch_size * sizeof(DTYPE_X));

        total_loss = 0.0f;    // 使用float类型做累计，避免half运算
        total_weight = 0.0f;  // 使用float类型做累计
    }

    __aicore__ inline void Process() {
        // 将weight加载到本地
        LocalTensor<DTYPE_X> weightLocal = weightBuf.AllocTensor<DTYPE_X>(class_num);
        DataCopy(weightLocal, weightGm[0], class_num);

        // 分配用于存储none模式下每个样本loss的本地buffer
        LocalTensor<DTYPE_X> lossLocal = lossBuf.AllocTensor<DTYPE_X>(batch_size);

        int32_t loopCount = (int32_t)batch_size;
        for (int32_t i = 0; i < loopCount; i += BUFFER_NUM) {
            // 双缓冲加载输入
            for (int32_t buf_idx = 0; buf_idx < BUFFER_NUM; ++buf_idx) {
                int32_t idx = i + buf_idx;
                if (idx < loopCount) {
                    CopyIn(idx, buf_idx);
                }
            }
            // 计算
            for (int32_t buf_idx = 0; buf_idx < BUFFER_NUM; ++buf_idx) {
                int32_t idx = i + buf_idx;
                if (idx < loopCount) {
                    Compute(idx, buf_idx, weightLocal, lossLocal);
                }
            }
        }

        // 根据reduction方式处理输出
        float final_loss = total_loss;   // 累计值为float
        float final_weight = total_weight;

        if (this->mode == 1) { // mean
            float output_f = 0.0f;
            if (final_weight != 0.0f) {
                output_f = final_loss / final_weight;
            }
            yGm.SetValue(0, (DTYPE_X)output_f);
        } else if (this->mode == 2) { // sum
            yGm.SetValue(0, (DTYPE_X)final_loss);
        } else { // none
            // 将lossLocal的数据输出
            DataCopy(yGm[0], lossLocal, batch_size);
        }

        // 设置total_weight
        yGm.SetValue(0, (DTYPE_X)final_weight, false, totalWeightGm);

        // 释放缓冲区
        lossBuf.FreeTensor(lossLocal);
        weightBuf.FreeTensor(weightLocal);
    }

private:
    __aicore__ inline void CopyIn(int32_t idx, int32_t buf_idx) {
        // 分配class_num个DTYPE_X空间和1个int32空间
        LocalTensor<DTYPE_X> xLocal = inQueueIN.AllocTensor<DTYPE_X>(class_num);
        LocalTensor<int32_t> targetLocal = inQueueIN.AllocTensor<int32_t>(1);

        // 拷贝x和target
        DataCopy(xLocal, xGm[idx * class_num], class_num);
        DataCopy(targetLocal, targetGmInt[idx], 1);

        // 入队
        inQueueIN.EnQue(xLocal);
        inQueueIN.EnQue(targetLocal);
    }

    __aicore__ inline void Compute(int32_t idx, int32_t buf_idx, LocalTensor<DTYPE_X>& weightLocal, LocalTensor<DTYPE_X>& lossLocal) {
        // 出队时要按照入队顺序
        LocalTensor<DTYPE_X> xLocal = inQueueIN.DeQue<DTYPE_X>();
        LocalTensor<int32_t> targetLocal = inQueueIN.DeQue<int32_t>();

        int32_t target_index = targetLocal.GetValue(0);

        DTYPE_X cur_loss = (DTYPE_X)0.0f;
        DTYPE_X cur_weight_val = (DTYPE_X)0.0f;

        if (target_index != this->ignore_index && target_index >= 0 && target_index < (int32_t)this->class_num) {
            // 将input_value与weight_value转为float计算
            float input_val_f = static_cast<float>(xLocal.GetValue((uint32_t)target_index));
            float weight_val_f = static_cast<float>(weightLocal.GetValue((uint32_t)target_index));

            float cur_loss_f = -input_val_f * weight_val_f;
            float cur_weight_f = weight_val_f;

            cur_loss = (DTYPE_X)cur_loss_f;
            cur_weight_val = (DTYPE_X)cur_weight_f;

            // 累加total_loss和total_weight时用float避免half运算
            total_loss += cur_loss_f;
            total_weight += cur_weight_f;
        } else {
            // 没有加权，不计入统计
            float cur_loss_f = 0.0f;
            float cur_weight_f = 0.0f;
            total_loss += cur_loss_f;
            total_weight += cur_weight_f;
        }

        // 保存当前样本的损失
        lossLocal.SetValue((uint32_t)idx, cur_loss);

        inQueueIN.FreeTensor(xLocal);
        inQueueIN.FreeTensor(targetLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueIN;
    TBuf<> weightBuf;
    TBuf<> lossBuf;
    GlobalTensor<DTYPE_X> xGm;
    // 为简化，只处理int32 target，实际如需支持int64可增加Cast过程
    GlobalTensor<int32_t> targetGmInt;
    GlobalTensor<DTYPE_X> weightGm;
    GlobalTensor<DTYPE_X> yGm;
    GlobalTensor<DTYPE_X> totalWeightGm;

    int mode;
    int ignore_index;
    uint32_t batch_size;
    uint32_t class_num;
    uint32_t tile_num;
    uint32_t tile_size;
    uint32_t last_tile_size;

    float total_loss;   // 使用float进行累加避免half/bf16算术限制
    float total_weight; // 同上
};

extern "C" __global__ __aicore__ void nll_loss(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR total_weight, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);

    KernelNLLLoss op;
    op.Init(x, target, weight, y, total_weight,
            tiling_data.mode, tiling_data.ignore_index,
            tiling_data.batch_size, tiling_data.class_num,
            tiling_data.tile_num, tiling_data.tile_size,
            tiling_data.last_tile_size);
    op.Process();
}
