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
        targetGm.SetGlobalBuffer((__gm__ int32_t*)target, batch_size);
        weightGm.SetGlobalBuffer((__gm__ DTYPE_X*)weight, class_num);
        yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y, batch_size);
        totalWeightGm.SetGlobalBuffer((__gm__ DTYPE_X*)total_weight, 1);

        // 初始化队列和缓冲区
        // 对于队列类型(比如inQueueIN)，需要3参数：TQue, BUFFER_NUM, size
        pipe.InitBuffer(inQueueIN, BUFFER_NUM, class_num * sizeof(DTYPE_X) + sizeof(int32_t));

        // 对于TBuf，需要2参数：TBuf, size
        pipe.InitBuffer(weightBuf, class_num * sizeof(DTYPE_X));
        pipe.InitBuffer(lossBuf, batch_size * sizeof(DTYPE_X));

        // 新增float类型的中间缓冲
        // 注意：fXBuf需要存储class_num个float
        pipe.InitBuffer(fXBuf, class_num * sizeof(float));
        pipe.InitBuffer(fWBuf, class_num * sizeof(float));
        pipe.InitBuffer(fLossFloatBuf, batch_size * sizeof(float));

        // 用于最终标量输出的缓冲区 (finalYLocal, finalTWLocal) 和临时float张量 (tmpYFloat, tmpTWFloat)
        pipe.InitBuffer(finalYBuf, sizeof(DTYPE_X));
        pipe.InitBuffer(finalTWBuf, sizeof(DTYPE_X));
        pipe.InitBuffer(tmpYFloatBuf, sizeof(float));
        pipe.InitBuffer(tmpTWFloatBuf, sizeof(float));
    }

    __aicore__ inline void Process() {
        // 将weight加载并转float
        LocalTensor<DTYPE_X> weightLocal = weightBuf.AllocTensor<DTYPE_X>();
        DataCopy(weightLocal, weightGm[0], class_num);

        LocalTensor<float> fWLocal = fWBuf.AllocTensor<float>();
        Cast(fWLocal, weightLocal, RoundMode::CAST_NONE, class_num);

        // 分配float格式的loss缓冲，用于none模式保存逐元素loss
        LocalTensor<float> fLossLocal = fLossFloatBuf.AllocTensor<float>();
        Duplicate(fLossLocal, 0.0f, batch_size);

        int32_t loopCount = (int32_t)batch_size;
        for (int32_t i = 0; i < loopCount; i += BUFFER_NUM) {
            for (int32_t buf_idx = 0; buf_idx < BUFFER_NUM; ++buf_idx) {
                int32_t idx = i + buf_idx;
                if (idx < loopCount) {
                    CopyIn(idx, buf_idx);
                }
            }
            for (int32_t buf_idx = 0; buf_idx < BUFFER_NUM; ++buf_idx) {
                int32_t idx = i + buf_idx;
                if (idx < loopCount) {
                    Compute(idx, buf_idx, fWLocal, fLossLocal);
                }
            }
        }

        // 计算最终输出
        float final_y_f = 0.0f;
        float final_tw_f = total_weight_f;

        if (this->mode == 1) { // mean
            if (total_weight_f != 0) {
                final_y_f = total_loss_f / total_weight_f;
            } else {
                final_y_f = 0.0f;
            }
        } else if (this->mode == 2) { // sum
            final_y_f = total_loss_f;
        } else { 
            // none模式下，将fLossLocal转回DTYPE_X写出
            LocalTensor<DTYPE_X> lossLocal = lossBuf.AllocTensor<DTYPE_X>();
            Cast(lossLocal, fLossLocal, RoundMode::CAST_NONE, batch_size);
            DataCopy(yGm[0], lossLocal, batch_size);
            lossBuf.FreeTensor(lossLocal);
        }

        // 创建标量张量的本地tensor
        LocalTensor<DTYPE_X> finalYLocal = finalYBuf.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_X> finalTWLocal = finalTWBuf.AllocTensor<DTYPE_X>();
        LocalTensor<float> tmpYFloat = tmpYFloatBuf.AllocTensor<float>();
        LocalTensor<float> tmpTWFloat = tmpTWFloatBuf.AllocTensor<float>();

        if (this->mode == 1 || this->mode == 2) {
            Duplicate(tmpYFloat, final_y_f, 1);
            Duplicate(tmpTWFloat, final_tw_f, 1);

            Cast(finalYLocal, tmpYFloat, RoundMode::CAST_NONE, 1);
            Cast(finalTWLocal, tmpTWFloat, RoundMode::CAST_NONE, 1);

            DataCopy(yGm[0], finalYLocal, 1);
            DataCopy(totalWeightGm[0], finalTWLocal, 1);
        } else {
            // none模式下只需要写回total_weight
            Duplicate(tmpTWFloat, final_tw_f, 1);
            Cast(finalTWLocal, tmpTWFloat, RoundMode::CAST_NONE, 1);
            DataCopy(totalWeightGm[0], finalTWLocal, 1);
        }

        // 释放缓冲区
        weightBuf.FreeTensor(weightLocal);
        fWBuf.FreeTensor(fWLocal);
        fLossFloatBuf.FreeTensor(fLossLocal);
        finalYBuf.FreeTensor(finalYLocal);
        finalTWBuf.FreeTensor(finalTWLocal);
        tmpYFloatBuf.FreeTensor(tmpYFloat);
        tmpTWFloatBuf.FreeTensor(tmpTWFloat);
    }

private:
    __aicore__ inline void CopyIn(int32_t idx, int32_t buf_idx) {
        LocalTensor<DTYPE_X> xLocal = inQueueIN.AllocTensor<DTYPE_X>();
        LocalTensor<int32_t> targetLocal = inQueueIN.AllocTensor<int32_t>();

        DataCopy(xLocal, xGm[idx * class_num], class_num);
        DataCopy(targetLocal, targetGm[idx], 1);

        inQueueIN.EnQue(xLocal);
        inQueueIN.EnQue(targetLocal);
    }

    __aicore__ inline void Compute(int32_t idx, int32_t buf_idx,
                                  LocalTensor<float>& fWLocal,
                                  LocalTensor<float>& fLossLocal) {
        LocalTensor<DTYPE_X> xLocal = inQueueIN.DeQue<DTYPE_X>();
        LocalTensor<int32_t> targetLocal = inQueueIN.DeQue<int32_t>();

        // Cast xLocal->float
        LocalTensor<float> fXLocal = fXBuf.AllocTensor<float>();
        Cast(fXLocal, xLocal, RoundMode::CAST_NONE, class_num);

        int32_t target_index = targetLocal.GetValue(0);

        float cur_loss = 0.0f;
        float cur_weight = 0.0f;

        if (target_index != this->ignore_index && target_index >= 0 && target_index < (int32_t)this->class_num) {
            float input_value = fXLocal.GetValue((uint32_t)target_index);
            float weight_value = fWLocal.GetValue((uint32_t)target_index);

            cur_loss = -input_value * weight_value;
            cur_weight = weight_value;
        }

        if (this->mode == 3) { // none模式存单独loss
            fLossLocal.SetValue((uint32_t)idx, cur_loss);
        }

        total_loss_f += cur_loss;
        total_weight_f += cur_weight;

        inQueueIN.FreeTensor(xLocal);
        inQueueIN.FreeTensor(targetLocal);
        fXBuf.FreeTensor(fXLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueIN;
    TBuf<> weightBuf;
    TBuf<> lossBuf;
    TBuf<> fXBuf;
    TBuf<> fWBuf;
    TBuf<> fLossFloatBuf;

    // 新增的单元素缓冲区
    TBuf<> finalYBuf;
    TBuf<> finalTWBuf;
    TBuf<> tmpYFloatBuf;
    TBuf<> tmpTWFloatBuf;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<int32_t> targetGm;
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

    float total_loss_f;
    float total_weight_f; 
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
