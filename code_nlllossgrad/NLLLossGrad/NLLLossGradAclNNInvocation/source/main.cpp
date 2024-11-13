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


protected:
    OperatorDesc CreateOpDesc()
    {
        // define operator

        aclFormat format = ACL_FORMAT_ND;

        OperatorDesc opDesc;
        opDesc.dtype = attr_type;


        if(dimension==-5){
            opDesc.ignore_index=-100;
        }
        else{
            opDesc.ignore_index=dimension;
        }

        if(output_dim==2){
            opDesc.reduction=new char[7];
    opDesc.reduction[0]='m';
    opDesc.reduction[1]='e';
    opDesc.reduction[2]='a';
    opDesc.reduction[3]='n';
    opDesc.reduction[4]='\0';
        }

        else if(output_dim==3){
             opDesc.reduction=new char[7];
    opDesc.reduction[0]='s';
    opDesc.reduction[1]='u';
    opDesc.reduction[2]='m';

    opDesc.reduction[3]='\0';
        }
        else{
             opDesc.reduction=new char[7];

            opDesc.reduction[0]='n';
    opDesc.reduction[1]='o';
    opDesc.reduction[2]='n';
    opDesc.reduction[3]='e';
    opDesc.reduction[4]='\0';
        }


        opDesc.AddInputTensorDesc(attr_type, input_x.size(), input_x.data(), format);
        opDesc.AddInputTensorDesc(attr_type, input_ygrad.size(), input_ygrad.data(), format);
        opDesc.AddInputTensorDesc(ACL_INT32, input_target.size(), input_target.data(), format);

        opDesc.AddInputTensorDesc(attr_type, input_weight.size(), input_weight.data(), format);
        opDesc.AddInputTensorDesc(attr_type, input_totalweight.size(), input_totalweight.data(), format);

        opDesc.AddOutputTensorDesc(attr_type, output_y.size(), output_y.data(), format);
        return opDesc;
    }

    bool SetInputData(OpRunner &runner)
    {
        size_t fileSize = 0;
        ReadFile(m_casePath + "/input/input_x.bin", fileSize, runner.GetInputBuffer<void>(0), runner.GetInputSize(0));
        ReadFile(m_casePath + "/input/input_ygrad.bin", fileSize, runner.GetInputBuffer<void>(1), runner.GetInputSize(1));
        ReadFile(m_casePath + "/input/input_target.bin", fileSize, runner.GetInputBuffer<void>(2), runner.GetInputSize(2));
        ReadFile(m_casePath + "/input/input_weight.bin", fileSize, runner.GetInputBuffer<void>(3), runner.GetInputSize(3));
        ReadFile(m_casePath + "/input/input_totalweight.bin", fileSize, runner.GetInputBuffer<void>(4), runner.GetInputSize(4));

        INFO_LOG("Set input success");
        return true;
    }

    bool ProcessOutputData(OpRunner &runner)
    {
        WriteFile(m_casePath + "/output/output_y.bin", runner.GetOutputBuffer<void>(0), runner.GetOutputSize(0));
        float* test = (float*)runner.GetOutputBuffer<void>(0);
        
        INFO_LOG("Write output success");
        return true;
    }

public:
    void parseParams(const std::vector<std::string> &params)
    {
        input_dim = std::stoll(params[0]);
        for (int i = 0; i < 2; ++i) {  
            int64_t axis = std::stoll(params[i]);

            input_x.push_back(axis);  
            output_y.push_back(axis);  
            
        }  
        int64_t axis = std::stoll(params[0]);

        input_target.push_back(axis); 
        axis = std::stoll(params[1]);

        input_weight.push_back(axis);  


        dimension = std::stoll(params[2]);

        if(dimension==1){
attr_type=ACL_FLOAT;
        }
        else{
attr_type=ACL_FLOAT16;

        }
        output_dim = std::stoll(params[3]);
        if(output_dim==1){
        axis = std::stoll(params[0]);
        input_ygrad.push_back(axis);
        }else{
        input_ygrad.push_back(1);
        }
        input_totalweight.push_back(1);
        dimension = std::stoll(params[4]);
       


        
    }

    void setCasePath(const std::string &path) {
        m_casePath = path;
    }

    aclDataType convertC10TypeToAclType(int type) {
        switch (type) {
            case 7:
                return ACL_BF16;
            case 6:
                return ACL_FLOAT;
            case 5:
                return ACL_FLOAT16;
            case 4:
                return ACL_INT64;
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
    int64_t input_dim{};
    std::vector<int64_t> input_x;
    std::vector<int64_t> input_target;
    std::vector<int64_t> input_weight;
    std::vector<int64_t> input_ygrad;
    std::vector<int64_t> input_totalweight;
    int64_t dimension{};
    int64_t output_dim{};
    std::vector<int64_t> output_y;
    int64_t index;
    aclDataType input_type;
    aclDataType dim_type;
    aclDataType output_type;
    aclDataType attr_type = ACL_INT64;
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