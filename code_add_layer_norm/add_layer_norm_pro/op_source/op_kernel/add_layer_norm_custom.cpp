#include "kernel_operator.h"
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 1;

template <typename DTYPE_IN>
class KernelAddLayerNorm {
 public:
  __aicore__ inline KernelAddLayerNorm() {}
  __aicore__ inline void InitTiling(GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    rowNum = tiling_data.rowNum;        // 单核处理的 行数 小块
    rowNumSp = tiling_data.rowNumSp;    // 大块行数
    rowLength = tiling_data.rowLength;  // 每行长度
    blockPivot = tiling_data.blockPivot;// 大核数量
    tileLoop = tiling_data.tileLoop;    // 核内分块 每小块行数
    tileLength = tiling_data.tileLength;// 单块数据长度
    loopCount = tiling_data.loopCount;  // 单核 循环执行的次数
    factor = tiling_data.factor;
    mfactor = tiling_data.mfactor;      // -1 / n  求均值系数
    eps = tiling_data.eps;
  }
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR gamma, GM_ADDR beta, GM_ADDR z,
                              GM_ADDR tiling) {
    InitTiling(tiling);

    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

    this->leftRow = this->rowNum % this->tileLoop;// 尾块行数
    if (GetBlockIdx() < this->blockPivot) {
      // 大核多处理一行
      this->rowNum = this->rowNumSp;
      this->leftRow += 1;
    }

    this->blockLength = this->rowNum * this->rowLength; // 单核处理的数据量
    uint32_t offset = 0;
    if (GetBlockIdx() < this->blockPivot) {
      // 大块 核
      offset = this->blockLength * GetBlockIdx();
    } else {
      // 小核的数据偏移量
      // 每个大核多处理一行，总共 blockPivot 个大核，每行长度 rowLength
      // 大核总共多处理了 this->rowLength * this->blockPivot 数据量
      offset = this->blockLength * GetBlockIdx() +
               this->rowLength * this->blockPivot;
    }

    // 当前核 输入输出数据偏移
    xGm.SetGlobalBuffer((__gm__ DTYPE_IN *)x + offset, this->blockLength);
    yGm.SetGlobalBuffer((__gm__ DTYPE_IN *)y + offset, this->blockLength);
    zGm.SetGlobalBuffer((__gm__ DTYPE_IN *)z + offset, this->blockLength);

    gammaGm.SetGlobalBuffer((__gm__ DTYPE_IN *)gamma, this->rowLength);
    betaGm.SetGlobalBuffer((__gm__ DTYPE_IN *)beta, this->rowLength);

    pipe.InitBuffer(queueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_IN));
    pipe.InitBuffer(queueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_IN));
    pipe.InitBuffer(queueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_IN));

    pipe.InitBuffer(tmpBuffer1, 64 * sizeof(DTYPE_IN)); // 存每行均值 这里最大 128 行 
    pipe.InitBuffer(tmpBuffer2, 64 * sizeof(DTYPE_IN));
    pipe.InitBuffer(onesBuffer, 64 * sizeof(DTYPE_IN));

    pipe.InitBuffer(queueGamma, 1, this->rowLength * sizeof(DTYPE_IN));
    pipe.InitBuffer(queueBeta, 1, this->rowLength * sizeof(DTYPE_IN));
  }
  __aicore__ inline void Process() {
    // 整的分块 * loopCount次
    for (int32_t i = 0; i < this->loopCount; i++) {
      CopyIn(i, this->tileLoop); // 每次处理 tileLoop 行
      Compute(i, this->tileLoop);
      CopyOut(i, this->tileLoop);
    }
    // 尾块行数
    if (this->leftRow > 0) {
      CopyIn(this->loopCount, this->leftRow); // 最后一次处理 leftRow 行
      Compute(this->loopCount, this->leftRow);
      CopyOut(this->loopCount, this->leftRow);
    }
  }

 private:
  // 数据拷贝
  __aicore__ inline void CopyIn(int32_t progress, int32_t rowNum) {
    LocalTensor<DTYPE_IN> xLocal = queueX.AllocTensor<DTYPE_IN>();
    LocalTensor<DTYPE_IN> yLocal = queueY.AllocTensor<DTYPE_IN>();
    LocalTensor<DTYPE_IN> gammaLocal = queueGamma.AllocTensor<DTYPE_IN>();
    LocalTensor<DTYPE_IN> betaLocal = queueBeta.AllocTensor<DTYPE_IN>();
    DataCopy(xLocal, xGm[progress * this->tileLength],
             this->rowLength * rowNum); // 行数rowNum 每行长度 this->rowLength
    DataCopy(yLocal, yGm[progress * this->tileLength],
             this->rowLength * rowNum);       
    DataCopy(gammaLocal, gammaGm[0], this->rowLength);
    DataCopy(betaLocal, betaGm[0], this->rowLength);
    queueX.EnQue(xLocal);
    queueY.EnQue(yLocal);
    queueGamma.EnQue(gammaLocal);
    queueBeta.EnQue(betaLocal);
  }

  __aicore__ inline void Compute(int32_t progress, int32_t rowNum) {
    LocalTensor<DTYPE_IN> xLocal = queueX.DeQue<DTYPE_IN>();
    LocalTensor<DTYPE_IN> yLocal = queueY.DeQue<DTYPE_IN>();
    LocalTensor<DTYPE_IN> gammaLocal = queueGamma.DeQue<DTYPE_IN>();
    LocalTensor<DTYPE_IN> betaLocal = queueBeta.DeQue<DTYPE_IN>();

    LocalTensor<DTYPE_IN> tmpTensor1 = tmpBuffer1.Get<DTYPE_IN>();
    LocalTensor<DTYPE_IN> tmpTensor2 = tmpBuffer2.Get<DTYPE_IN>();
    LocalTensor<DTYPE_IN> onesLocal = onesBuffer.Get<DTYPE_IN>();
    LocalTensor<DTYPE_IN> zLocal = queueZ.AllocTensor<DTYPE_IN>();
    Duplicate<DTYPE_IN>(onesLocal, 1.0f, this->tileLoop); // 复制初始化为1的 onesLocal

    // x = x+y
    for (uint32_t j = 0; j < rowNum; ++j) {
      uint32_t buffIndex = j * this->rowLength;
      Add(xLocal[buffIndex], xLocal[buffIndex], yLocal[buffIndex], this->rowLength);
    }
    // t = sum(x)
    for (uint32_t j = 0; j < rowNum; ++j) {
      uint32_t buffIndex = j * this->rowLength;
      // 求每一行数据的和
      ReduceSum<DTYPE_IN>(tmpTensor2[j], xLocal[buffIndex], tmpTensor1, this->rowLength);
    }
    // z = sum * -1/rowLength
    Muls(zLocal, tmpTensor2, (DTYPE_IN)this->mfactor, rowNum); // 求 均值 * -1
    // x = x - mean(x)
    for (uint32_t j = 0; j < rowNum; ++j) {
      uint32_t buffIndex = j * this->rowLength;
      // 减去 均值
      Adds(xLocal[buffIndex], xLocal[buffIndex], zLocal.GetValue(j), this->rowLength);
    }
    
    // 平方 z = (x - mean(x)) * (x - mean(x))
    for (uint32_t j = 0; j < rowNum; ++j) {
      uint32_t buffIndex = j * this->rowLength;
      Mul(zLocal[buffIndex], xLocal[buffIndex], xLocal[buffIndex], this->rowLength);
    }
    for (uint32_t j = 0; j < rowNum; ++j) {
      // 每行 求 差平方和 
      uint32_t buffIndex = j * this->rowLength;
      ReduceSum<DTYPE_IN>(tmpTensor2[j], zLocal[buffIndex], tmpTensor1, this->rowLength);
    }
    Muls(tmpTensor2, tmpTensor2, (DTYPE_IN)this->factor, rowNum);// 均值
    Adds(tmpTensor2, tmpTensor2, (DTYPE_IN)this->eps, rowNum);   // + eps 
    Sqrt(tmpTensor2, tmpTensor2, rowNum);              // 开平方
    // 上面得到 均方差  std

    Div(tmpTensor2, onesLocal, tmpTensor2, rowNum);    // 倒数
    
    // 乘倒数 归一化
    for (uint32_t j = 0; j < rowNum; ++j) {
      uint32_t buffIndex = j * this->rowLength;
      Muls(zLocal[buffIndex], xLocal[buffIndex], tmpTensor2.GetValue(j), this->rowLength);
    }
    
    // 缩放 和 平移
    for (uint32_t j = 0; j < rowNum; ++j) {
      uint32_t buffIndex = j * this->rowLength;
      Mul(zLocal[buffIndex], zLocal[buffIndex], gammaLocal, this->rowLength);// 缩放
      Add(zLocal[buffIndex], zLocal[buffIndex], betaLocal, this->rowLength); // 平移
    }

    queueZ.EnQue<DTYPE_IN>(zLocal);
    queueGamma.FreeTensor(gammaLocal);
    queueBeta.FreeTensor(betaLocal);
    queueX.FreeTensor(xLocal);
    queueY.FreeTensor(yLocal);
  }

  __aicore__ inline void CopyOut(int32_t progress, int32_t rowNum) {
    LocalTensor<DTYPE_IN> zLocal = queueZ.DeQue<DTYPE_IN>();
    // 拷贝输出
    DataCopy(zGm[progress * this->tileLength], zLocal, rowNum * this->rowLength);

    queueZ.FreeTensor(zLocal);
  }

 private:
  TPipe pipe;
  TBuf<QuePosition::VECCALC> tmpBuffer1, tmpBuffer2, onesBuffer;
  TQue<QuePosition::VECIN, BUFFER_NUM> queueX;
  TQue<QuePosition::VECIN, BUFFER_NUM> queueY;
  TQue<QuePosition::VECIN, 1> queueGamma, queueBeta;
  TQue<QuePosition::VECOUT, BUFFER_NUM> queueZ;
  GlobalTensor<DTYPE_IN> xGm;
  GlobalTensor<DTYPE_IN> yGm;
  GlobalTensor<DTYPE_IN> gammaGm;
  GlobalTensor<DTYPE_IN> betaGm;
  GlobalTensor<DTYPE_IN> zGm;

  uint32_t blockLength = 0;
  uint32_t leftRow = 0;
  uint32_t rowNum = 341;
  uint32_t rowNumSp = 342;
  uint32_t rowLength = 1024;      // 每行 1024
  uint32_t blockPivot = 16;       // 大核数量
  uint32_t tileLoop = 8;          // 每块 8 行
  uint32_t tileLength = 8 * 1024; // 每块数据量  8*1024
  uint32_t loopCount = 42;
  float factor = 0.0009765625;
  float mfactor = -0.0009765625;
  float eps = 1e-5;
};
extern "C" __global__ __aicore__ void add_layer_norm_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR gamma, GM_ADDR beta, GM_ADDR res_out, GM_ADDR workspace,
    GM_ADDR tiling) {
  // 编译器会传入参数 DTYPE_X DTYPE_Y DTYPE_GEMMA DTYPE_BETA
  KernelAddLayerNorm<DTYPE_X> op;
  op.Init(x, y, gamma, beta, res_out, tiling);
  op.Process();
}
