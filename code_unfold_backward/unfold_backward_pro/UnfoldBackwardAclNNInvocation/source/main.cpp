#include <cstdlib>
#include <cstring>
#include <fstream>

#include "acl_macro_helper.h"
#include "common.h"

#include "operator_desc.h"
#include "op_runner.h"

#include "data_gen.h"
#include "args_parser.h"

bool g_isDevice = false;

class Application
{
public:
    void Init()
    {
        CHECK_ACL(aclInit(nullptr));
        int32_t deviceId = 0;
        CHECK_ACL(aclrtSetDevice(deviceId));
        CHECK_ACL(aclrtCreateContext(&m_context, deviceId));
        CHECK_ACL(aclrtCreateStream(&m_stream));

        if (m_stream)
        {
            INFO_LOG("Stream Success");
        }
        else
        {
            ERROR_LOG("Stream Failure");
        }
    }

    bool RunOp()
    {
        OperatorDesc opDesc = CreateOpDesc();

        OpRunner opRunner(&opDesc);
        opRunner.SetSize(m_size);
        opRunner.SetStep(m_step);
        opRunner.SetGradInDimStride(m_grad_in_dim_stride);
        opRunner.SetGradInLastDimStride(m_grad_in_last_dim_stride);
        opRunner.SetGradInDimSize(m_grad_in_dim_size);
        opRunner.SetGradOutDimStride(m_grad_out_dim_stride);
        opRunner.SetStride(m_strides_loop);
        if (!opRunner.Init())
        {
            ERROR_LOG("Init OpRunner failed");
            return false;
        }

        // Load inputs
        if (!SetInputData(opRunner))
        {
            ERROR_LOG("Set input data failed");
            return false;
        }

        // Run op
        if (!opRunner.RunOp())
        {
            ERROR_LOG("Run op failed");
            return false;
        }

        if (!ProcessOutputData(opRunner))
        {
            ERROR_LOG("Process output data failed");
            return false;
        }

        // opRunner.PrintOutput(0);

        opRunner.Profile();

        return true;
    }

    void setType(aclDataType type) { m_type = type; }

protected:
    OperatorDesc CreateOpDesc()
    {
        // define operator
        std::vector<int64_t> grad_in_shape{m_grad_in_numel};
        std::vector<int64_t> idx_dim_shape{m_idx_dim_numel};
        std::vector<int64_t> nelems_shape{m_nelems_numel};
        std::vector<int64_t> grad_out_shape{m_grad_out_numel};
        aclFormat format = ACL_FORMAT_ND;
        OperatorDesc opDesc;
        opDesc.AddInputTensorDesc(m_type, grad_in_shape.size(), grad_in_shape.data(), format);
        opDesc.AddInputTensorDesc(ACL_INT64, idx_dim_shape.size(), idx_dim_shape.data(), format);
        opDesc.AddInputTensorDesc(ACL_INT64, nelems_shape.size(), nelems_shape.data(), format);
        opDesc.AddInputTensorDesc(ACL_INT64, nelems_shape.size(), nelems_shape.data(), format);
        opDesc.AddInputTensorDesc(ACL_INT64, nelems_shape.size(), nelems_shape.data(), format);
        opDesc.AddInputTensorDesc(ACL_INT64, nelems_shape.size(), nelems_shape.data(), format);
        opDesc.AddOutputTensorDesc(m_type, grad_out_shape.size(), grad_out_shape.data(), format);
        return opDesc;
    }

    bool SetInputData(OpRunner &runner)
    {
        size_t fileSize = 0;
        ReadFile(m_casePath + "/input/grad_in.bin", fileSize, runner.GetInputBuffer<void>(0), runner.GetInputSize(0));
        ReadFile(m_casePath + "/input/idx_dim.bin", fileSize, runner.GetInputBuffer<void>(1), runner.GetInputSize(1));
        ReadFile(m_casePath + "/input/nelemsTensor.bin", fileSize, runner.GetInputBuffer<void>(2), runner.GetInputSize(2));
        ReadFile(m_casePath + "/input/offset_grad_in_Tensor.bin", fileSize, runner.GetInputBuffer<void>(3), runner.GetInputSize(3));
        ReadFile(m_casePath + "/input/offset_idx_dim_Tensor.bin", fileSize, runner.GetInputBuffer<void>(4), runner.GetInputSize(4));
        ReadFile(m_casePath + "/input/offset_grad_out_Tensor.bin", fileSize, runner.GetInputBuffer<void>(5), runner.GetInputSize(5));

        INFO_LOG("Set input success");
        return true;
    }

    bool ProcessOutputData(OpRunner &runner)
    {
        WriteFile(m_casePath + "/output/result.bin", runner.GetOutputBuffer<void>(0), runner.GetOutputSize(0));
        float* test = (float*)runner.GetOutputBuffer<void>(0);
        
        INFO_LOG("Write output success");
        return true;
    }

public:
    void parseParams(const std::vector<std::string> &params)
    {
        m_grad_in_numel = std::stoll(params[0]);
        m_idx_dim_numel = std::stoll(params[1]);
        m_nelems_numel = std::stoll(params[2]);
        m_grad_out_numel = std::stoll(params[6]);
        m_type = convertC10TypeToAclType(std::stoll(params[7]));
        m_size = std::stoll(params[8]);
        m_step = std::stoll(params[9]);
        m_grad_in_dim_stride = std::stoll(params[10]);
        m_grad_in_last_dim_stride = std::stoll(params[11]);
        m_grad_in_dim_size = std::stoll(params[12]);
        m_grad_out_dim_stride = std::stoll(params[13]);
        m_strides_loop[0] = std::stoll(params[14]);
        m_strides_loop[1] = std::stoll(params[15]);
        m_strides_loop[2] = std::stoll(params[16]);
    }

    void setCasePath(const std::string &path) {
        m_casePath = path;
    }

    aclDataType convertC10TypeToAclType(int type) {
        switch (type) {
            case 6:
                return ACL_FLOAT;
            case 4:
                return ACL_INT64;
            case 5:
                return ACL_FLOAT16;
            case 3:
                return ACL_INT32;
            default:
                break;
        }
        return ACL_FLOAT;
    }

private:
    aclrtContext m_context{};
    aclrtStream m_stream{};

    std::string m_casePath = "../case/case1";
    int64_t m_grad_in_numel{};
    int64_t m_idx_dim_numel{};
    int64_t m_nelems_numel{};
    int64_t m_grad_out_numel{};
    aclDataType m_type{ACL_FLOAT};
    int64_t m_size{};
    int64_t m_step{};
    int64_t m_grad_in_dim_stride{};
    int64_t m_grad_in_last_dim_stride{};
    int64_t m_grad_in_dim_size{};
    int64_t m_grad_out_dim_stride{};
    int64_t m_strides_loop[3]{};
};

int main(int argc, char **argv)
{
    ArgsParser::s_parser.add("path", {"-p", "--path"}, true, "path");
    ArgsParser::s_parser.parse(argc, argv);

    std::string case_path{"../../case/case1"};
    if (ArgsParser::s_parser.isSet("path"))
    {
        case_path = ArgsParser::s_parser.getValueAsString("path", "../../case/case1");
    }

    std::string param_str{};
    std::fstream param_file(case_path + "/input/param.bin", std::ios::in | std::ios::binary);
    if (!param_file) {
        std::cout << "Fail to open" + case_path + "/input/param.bin" << std::endl;
        exit(EXIT_FAILURE);
    }
    std::getline(param_file, param_str);
    param_file.close();

    auto params = split(param_str, ' ');

    Application app{};
    app.setCasePath(case_path);
    app.parseParams(params);
    app.Init();
    app.RunOp();
    return EXIT_SUCCESS;
}