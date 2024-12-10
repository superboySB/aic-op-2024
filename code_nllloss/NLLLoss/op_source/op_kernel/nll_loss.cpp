#include "kernel_operator.h"
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2; // 启用双缓冲

class KernelNLLLoss {
public:
    __aicore__ inline KernelNLLLoss() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR total_weight_addr,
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

        // 假设target是int32类型
        GlobalTensor<int32_t> targetIntGm;
        targetIntGm.SetGlobalBuffer((__gm__ int32_t*)target, batch_size);
        targetGmInt = targetIntGm;

        weightGm.SetGlobalBuffer((__gm__ DTYPE_X*)weight, class_num);
        yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y, batch_size);
        totalWeightGm.SetGlobalBuffer((__gm__ DTYPE_X*)total_weight_addr, 1);

        pipe.InitBuffer(inQueueIN, BUFFER_NUM, class_num * sizeof(DTYPE_X) + sizeof(int32_t));
        pipe.InitBuffer(weightBuf, class_num * sizeof(DTYPE_X));
        pipe.InitBuffer(lossBuf, batch_size * sizeof(DTYPE_X));

        // 使用int记录总损失和权重，避免在半精度或bf16上运算
        total_loss = 0;
        total_weight = 0;
    }

    __aicore__ inline void Process() {
        LocalTensor<DTYPE_X> weightLocal = weightBuf.AllocTensor<DTYPE_X>();
        DataCopy(weightLocal, weightGm[0], class_num);

        LocalTensor<DTYPE_X> lossLocal = lossBuf.AllocTensor<DTYPE_X>();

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
                    Compute(idx, buf_idx, weightLocal, lossLocal);
                }
            }
        }

        // final_loss和final_weight存的是int类型，现在需要根据mode输出
        int final_loss_int = total_loss;
        int final_weight_int = total_weight;

        // 问题点：不能在半精度或bf16上直接比较或运算
        // 解决方法：用int判断，再在float上做除法，然后将结果转换回DTYPE_X
        if (this->mode == 1) { // mean
            DTYPE_X output = (DTYPE_X)0;
            if (final_weight_int != 0) {
                float out_f = (float)final_loss_int / (float)final_weight_int;
                output = (DTYPE_X)out_f; // 只做一次类型转换，不在bf16/half上运算
            }
            yGm.SetValue(0, output);
        } else if (this->mode == 2) { // sum
            DTYPE_X out_sum = (DTYPE_X)((float)final_loss_int); 
            yGm.SetValue(0, out_sum);
        } else { // none
            DataCopy(yGm[0], lossLocal, batch_size);
        }

        DTYPE_X tw_out = (DTYPE_X)((float)final_weight_int);
        totalWeightGm.SetValue(0, tw_out);

        lossBuf.FreeTensor(lossLocal);
        weightBuf.FreeTensor(weightLocal);
    }

private:
    __aicore__ inline void CopyIn(int32_t idx, int32_t buf_idx) {
        LocalTensor<DTYPE_X> xLocal = inQueueIN.AllocTensor<DTYPE_X>();
        LocalTensor<int32_t> targetLocal = inQueueIN.AllocTensor<int32_t>();

        DataCopy(xLocal, xGm[idx * class_num], class_num);
        DataCopy(targetLocal, targetGmInt[idx], 1);

        inQueueIN.EnQue(xLocal);
        inQueueIN.EnQue(targetLocal);
    }

    __aicore__ inline void Compute(int32_t idx, int32_t buf_idx, LocalTensor<DTYPE_X>& weightLocal, LocalTensor<DTYPE_X>& lossLocal) {
        LocalTensor<DTYPE_X> xLocal = inQueueIN.DeQue<DTYPE_X>();
        LocalTensor<int32_t> targetLocal = inQueueIN.DeQue<int32_t>();

        int32_t target_index = targetLocal.GetValue(0);

        DTYPE_X cur_loss = (DTYPE_X)0;
        // 不在半精度上进行算术运算，用float中转
        if (target_index != this->ignore_index && target_index >= 0 && target_index < (int32_t)this->class_num) {
            DTYPE_X input_val = xLocal.GetValue((uint32_t)target_index);
            DTYPE_X weight_val = weightLocal.GetValue((uint32_t)target_index);

            float iv = (float)input_val;
            float wv = (float)weight_val;
            float cur_loss_f = -iv * wv; // 在float上做运算
            cur_loss = (DTYPE_X)cur_loss_f;

            // 使用int累加避免在bf16/half上加法
            total_loss += (int)cur_loss_f;
            total_weight += (int)wv;
        } else {
            total_loss += 0;
            total_weight += 0;
        }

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

    int total_loss;   
    int total_weight; 
};

extern "C" __global__ __aicore__ void nll_loss(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR total_weight_addr, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);

    KernelNLLLoss op;
    op.Init(x, target, weight, y, total_weight_addr,
            tiling_data.mode, tiling_data.ignore_index,
            tiling_data.batch_size, tiling_data.class_num,
            tiling_data.tile_num, tiling_data.tile_size,
            tiling_data.last_tile_size);
    op.Process();
}
