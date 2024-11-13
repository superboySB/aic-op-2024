#include "kernel_operator.h"
using namespace AscendC;

class SoftCappingForward{
public:
    __aicore__ inline SoftCappingForward(){}

    __aicore__ inline int32_t Min(int32_t a, int32_t b)
    {
        return (a > b) ? (b) : (a);
    }
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t size)
    {
	    this->totalLength = size;
        this->blockLength = (size - 1)/GetBlockNum() + 1;
	    this->tileLength = 128;
        
        xGm.SetGlobalBuffer((__gm__ float *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ float *)y + this->blockLength * GetBlockIdx(), this->blockLength); 

        pipe.InitBuffer(tmpBuffer, this->tileLength * sizeof(float));
        pipe.InitBuffer(xInBuffer, this->tileLength * sizeof(float));
        pipe.InitBuffer(yOutBuffer, this->tileLength * sizeof(float));
    }

    __aicore__ inline void Process()
    {
	    int32_t realBlockLength = Min(this->blockLength, this->totalLength - this->blockLength * GetBlockIdx());
        int32_t loopCount = (realBlockLength - 1) / this->tileLength + 1;
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
        for (int32_t i = 0; i < loopCount; i++)
        {
            // 搬入操作
            if (i > 0)
            {
                WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }

	        LocalTensor<float> xLocal = xInBuffer.Get<float>();
	        int32_t realTile = this->tileLength;
	        if (i != loopCount -1)
            {
                DataCopy(xLocal, xGm[i * this->tileLength], realTile);
            }
            else if((realBlockLength - i *  this->tileLength)  % 8 == 0)
            {
                realTile = realBlockLength - i *  this->tileLength;
                DataCopy(xLocal, xGm[i * this->tileLength], realTile);
            }
            else
            {
                realTile = realBlockLength - i *  this->tileLength;
                DataCopyParams dataCopyParams;
                dataCopyParams.blockCount = 1;
                dataCopyParams.blockLen = realTile * sizeof(float);
                dataCopyParams.srcStride = 0;
                dataCopyParams.dstStride = 0;
            
                DataCopyPadParams dataCopyPadParams;
                dataCopyPadParams.isPad = true;
                dataCopyPadParams.rightPadding = (realTile + 8 - 1) / 8 * 8 - realTile;
                dataCopyPadParams.paddingValue = 0;
                DataCopyPad(xLocal, xGm[i * this->tileLength], dataCopyParams, dataCopyPadParams);
            }

            // 计算流程
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            pipe_barrier(PIPE_V);
            Muls(xLocal, xLocal, (float)0.02, realTile*sizeof(float));

            pipe_barrier(PIPE_V);
            LocalTensor<float> tmpLocal  = tmpBuffer.Get<float>();
            Tanh(tmpLocal, xLocal);

            pipe_barrier(PIPE_V);
            LocalTensor<float> yLocal = yOutBuffer.Get<float>();
            Muls(yLocal, tmpLocal, (float)50.0, realTile*sizeof(float));

            // 搬出操作
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            if (i != loopCount - 1)
            {
                DataCopy(yGm[i * this->tileLength], yLocal, this->tileLength);
            }
            else if((realBlockLength - i * this->tileLength)  % 8 == 0)
            {
                    DataCopy(yGm[i * this->tileLength], yLocal, realTile);
            }
            else
            {
                DataCopyParams dataCopyParams;
                dataCopyParams.blockCount = 1;
                dataCopyParams.blockLen = realTile * sizeof(float);
                dataCopyParams.srcStride = 0;
                dataCopyParams.dstStride = 0;

                DataCopyPad(yGm[i * this->tileLength], yLocal, dataCopyParams);
            }
            if (i < loopCount - 1){
                    SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(eventIdMte3ToMte2);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(eventIdMte2ToV);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(eventIdVToMte3);
    }
private:
    TPipe pipe;
    TBuf<> xInBuffer, yOutBuffer;
    TBuf<> tmpBuffer;
    GlobalTensor<float> xGm, yGm;
    uint32_t blockLength;
    uint32_t tileLength;
    uint32_t totalLength;
};

extern "C" __global__ __aicore__ void soft_capping_forward(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    SoftCappingForward op;
    op.Init(x, y, tiling_data.size);
    op.Process();

}
