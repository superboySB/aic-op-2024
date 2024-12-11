#include "kernel_operator.h"
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2; // 启用双缓冲

class KernelNLLLoss {
public:
    __aicore__ inline KernelNLLLoss() : total_loss_f(0.0f), total_weight_f(0.0f) {}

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

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, batch_size * class_num);
        targetGm.SetGlobalBuffer((__gm__ int32_t*)target, batch_size); // 假设target为int32，如果是int64需额外处理
        weightGm.SetGlobalBuffer((__gm__ DTYPE_X*)weight, class_num);
        yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y, batch_size);
        totalWeightGm.SetGlobalBuffer((__gm__ DTYPE_X*)total_weight, 1);

        // 初始化管道和缓冲区
        // 分配 (class_num * sizeof(DTYPE_X) + sizeof(int32_t)) 字节的缓冲给每个队列元素
        pipe.InitBuffer(inQueueIN, BUFFER_NUM, class_num * sizeof(DTYPE_X) + sizeof(int32_t));
        pipe.InitBuffer(weightBuf, class_num * sizeof(DTYPE_X));
        pipe.InitBuffer(lossBuf, batch_size * sizeof(DTYPE_X));
    }

    __aicore__ inline void Process() {
        // 将weight加载到本地
        LocalTensor<DTYPE_X> weightLocal = weightBuf.AllocTensor<DTYPE_X>(); // 大小在InitBuffer中已指定
        DataCopy(weightLocal, weightGm[0], class_num);

        // 分配一个LocalTensor用于存放loss
        LocalTensor<DTYPE_X> lossLocal = lossBuf.AllocTensor<DTYPE_X>();

        int32_t loopCount = (int32_t)batch_size;
        for (int32_t i = 0; i < loopCount; i += BUFFER_NUM) {
            // 双缓冲处理
            for (int32_t buf_idx = 0; buf_idx < BUFFER_NUM; ++buf_idx) {
                int32_t idx = i + buf_idx;
                if (idx < loopCount) {
                    CopyIn(idx, buf_idx);
                }
            }
            for (int32_t buf_idx = 0; buf_idx < BUFFER_NUM; ++buf_idx) {
                int32_t idx = i + buf_idx;
                if (idx < loopCount) {
                    Compute(idx, buf_idx, weightLocal, lossLocal);
                }
            }
        }

        // 根据reduction方式处理
        // 使用float进行计算，再转换回DTYPE_X写入
        DTYPE_X final_y = (DTYPE_X)0;
        DTYPE_X final_tw = (DTYPE_X)0;

        if (this->mode == 1) { // mean
            float output = 0.0f;
            if (total_weight_f != 0.0f) {
                output = total_loss_f / total_weight_f;
            }
            final_y = (DTYPE_X)output;
        } else if (this->mode == 2) { // sum
            final_y = (DTYPE_X)total_loss_f;
        } else { // none
            // 将lossLocal中的损失复制到yGm
            DataCopy(yGm[0], lossLocal, batch_size);
        }

        if (this->mode == 1 || this->mode == 2) {
            yGm.SetValue(0, final_y);
        }

        final_tw = (DTYPE_X)total_weight_f;
        totalWeightGm.SetValue(0, final_tw);

        // 释放缓冲区
        weightBuf.FreeTensor(weightLocal);
        lossBuf.FreeTensor(lossLocal);
    }

private:
    __aicore__ inline void CopyIn(int32_t idx, int32_t buf_idx) {
        // 从inQueueIN分配x和target的本地张量
        // 先分配x的数据区域（class_num个DTYPE_X）
        LocalTensor<DTYPE_X> xLocal = inQueueIN.AllocTensor<DTYPE_X>(class_num);
        // 再分配target的数据区域（1个int32_t）
        LocalTensor<int32_t> targetLocal = inQueueIN.AllocTensor<int32_t>(1);

        // 加载x和target
        DataCopy(xLocal, xGm[idx * class_num], class_num);
        DataCopy(targetLocal, targetGm[idx], 1);

        // 入队顺序必须与出队顺序匹配
        inQueueIN.EnQue(xLocal);
        inQueueIN.EnQue(targetLocal);
    }

    __aicore__ inline void Compute(int32_t idx, int32_t buf_idx, LocalTensor<DTYPE_X>& weightLocal, LocalTensor<DTYPE_X>& lossLocal) {
        // 出队顺序与入队顺序匹配
        LocalTensor<DTYPE_X> xLocal = inQueueIN.DeQue<DTYPE_X>();
        LocalTensor<int32_t> targetLocal = inQueueIN.DeQue<int32_t>();

        // 获取target值
        int32_t target_index = targetLocal.GetValue(0);

        float cur_loss = 0.0f;
        float cur_weight = 0.0f;

        if (target_index != this->ignore_index && target_index >= 0 && target_index < (int32_t)this->class_num) {
            // 从xLocal和weightLocal中取出值并转float计算
            float input_value = (float)xLocal.GetValue((uint32_t)target_index);
            float weight_value = (float)weightLocal.GetValue((uint32_t)target_index);

            // 计算损失
            cur_loss = -input_value * weight_value;
            cur_weight = weight_value;
        }

        // 将cur_loss转换回DTYPE_X存入lossLocal
        lossLocal.SetValue(idx, (DTYPE_X)cur_loss);

        // 累加total_loss和total_weight(使用float累积)
        total_loss_f += cur_loss;
        total_weight_f += cur_weight;

        inQueueIN.FreeTensor(xLocal);
        inQueueIN.FreeTensor(targetLocal);
    }

private:
    TPipe pipe;
    // inQueueIN用来存x和target的数据,一次CopyIn分配2个tensor
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueIN;
    TBuf<> weightBuf;
    TBuf<> lossBuf;
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<int32_t> targetGm; // 假设target为int32_t类型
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

    float total_loss_f;    // 用float累积
    float total_weight_f;  // 用float累积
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
