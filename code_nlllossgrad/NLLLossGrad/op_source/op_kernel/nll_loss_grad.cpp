#include "kernel_operator.h"

extern "C" __global__ __aicore__ void nll_loss_grad(GM_ADDR x, GM_ADDR y_grad, GM_ADDR target, GM_ADDR weight, GM_ADDR total_weight, GM_ADDR x_grad, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
}