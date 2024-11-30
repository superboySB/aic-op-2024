#include "kernel_operator.h"
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2; // 启用双缓冲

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

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, batch_size * class_num);
        targetGm.SetGlobalBuffer((__gm__ DTYPE_TARGET*)target, batch_size);
        weightGm.SetGlobalBuffer((__gm__ DTYPE_X*)weight, class_num);
        yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y, batch_size);
        totalWeightGm.SetGlobalBuffer((__gm__ DTYPE_X*)total_weight, 1);

        // 初始化管道和缓冲区
        pipe.InitBuffer(inQueueIN, BUFFER_NUM, class_num * sizeof(DTYPE_X) + sizeof(int32_t));
        pipe.InitBuffer(weightBuf, class_num * sizeof(DTYPE_X));
        pipe.InitBuffer(lossBuf, batch_size * sizeof(DTYPE_X));
    }

    __aicore__ inline void Process() {
        // 将weight加载到本地，并进行向量化
        LocalTensor<DTYPE_X> weightLocal = weightBuf.AllocTensor<DTYPE_X>();
        DataCopy(weightLocal, weightGm[0], class_num);

        // 初始化total_loss和total_weight
        DTYPE_X total_loss = 0;
        DTYPE_X total_weight = 0;

        int32_t loopCount = batch_size;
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
                    Compute(idx, buf_idx, weightLocal);
                }
            }
        }

        // 根据reduction方式处理
        if (this->mode == 1) { // mean
            DTYPE_X output = 0;
            if (total_weight != 0) {
                output = total_loss / total_weight;
            }
            yGm.SetValue(0, output);
        } else if (this->mode == 2) { // sum
            yGm.SetValue(0, total_loss);
        } else { // none
            // 将lossBuf中的损失复制到yGm
            DataCopy(yGm[0], lossBuf.Get<DTYPE_X>(), batch_size);
        }

        // 设置total_weight
        totalWeightGm.SetValue(0, total_weight);

        // 释放缓冲区
        weightBuf.FreeTensor(weightLocal);
    }

private:
    __aicore__ inline void CopyIn(int32_t idx, int32_t buf_idx) {
        LocalTensor<DTYPE_X> xLocal = inQueueIN.AllocTensor<DTYPE_X>(buf_idx * (class_num + 1));
        LocalTensor<int32_t> targetLocal = xLocal[class_num]; // 放在xLocal后面

        // 加载x和target
        DataCopy(xLocal, xGm[idx * class_num], class_num);
        DataCopy(targetLocal, targetGm[idx], 1);

        inQueueIN.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t idx, int32_t buf_idx, LocalTensor<DTYPE_X>& weightLocal) {
        LocalTensor<DTYPE_X> xLocal = inQueueIN.DeQue<DTYPE_X>();
        LocalTensor<int32_t> targetLocal = xLocal[class_num]; // 放在xLocal后面

        // 获取target值
        int32_t target_index = targetLocal.GetValue(0);

        // 检查ignore_index
        DTYPE_X cur_loss = 0;
        DTYPE_X cur_weight = 0;

        if (target_index != this->ignore_index && target_index >= 0 && target_index < this->class_num) {
            DTYPE_X input_value = xLocal.GetValue(target_index);
            DTYPE_X weight_value = weightLocal.GetValue(target_index);

            // 计算损失：-log_prob * weight
            cur_loss = -input_value * weight_value;
            cur_weight = weight_value;
        }

        // 保存当前样本的损失
        lossBuf.SetValue(idx, cur_loss);

        // 累加total_loss和total_weight
        // 为了避免串行的加法操作，使用向量化的方式处理
        total_loss += cur_loss;
        total_weight += cur_weight;

        inQueueIN.FreeTensor(xLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueIN;
    TBuf<> weightBuf;
    TBuf<> lossBuf;
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_TARGET> targetGm;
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

    DTYPE_X total_loss;
    DTYPE_X total_weight;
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
