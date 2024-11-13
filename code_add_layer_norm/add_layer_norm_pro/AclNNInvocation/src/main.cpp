/**
* @file main.cpp
*
* Copyright (C) 2023. Huawei Technologies Co., Ltd. All rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/
#include <cstdint>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>

#include "acl/acl.h"
#include "op_runner.h"

#include "common.h"

#include "args_parser.h"

bool g_isDevice = false;
int deviceId = 0;

OperatorDesc CreateOpDesc(int m, int k, aclDataType dataType)
{
    //int m = 10240; // 1024 10240 16384
    //int k = 1024;
    // define operator
    std::vector<int64_t> input_x { m, k };
    std::vector<int64_t> input_y { m, k };
    std::vector<int64_t> input_gamma { k };
    std::vector<int64_t> input_beta { k };
    std::vector<int64_t> output_z { m, k };
    //aclDataType dataType = ACL_FLOAT;
    aclFormat format = ACL_FORMAT_ND;

    OperatorDesc opDesc;
    opDesc.AddInputTensorDesc(dataType, input_x.size(), input_x.data(), format);
    opDesc.AddInputTensorDesc(dataType, input_y.size(), input_y.data(), format);
    opDesc.AddInputTensorDesc(dataType, input_gamma.size(), input_gamma.data(), format);
    opDesc.AddInputTensorDesc(dataType, input_beta.size(), input_beta.data(), format);

    opDesc.AddOutputTensorDesc(dataType, output_z.size(), output_z.data(), format);
    opDesc.epsilon = 1e-5;
    return opDesc;
}

bool SetInputData(OpRunner &runner, const std::string path)
{
    size_t fileSize = 0;
    ReadFile(path + "/input_x.bin", fileSize, runner.GetInputBuffer<void>(0), runner.GetInputSize(0));
    ReadFile(path + "/input_y.bin", fileSize, runner.GetInputBuffer<void>(1), runner.GetInputSize(1));
    ReadFile(path + "/input_gamma.bin", fileSize, runner.GetInputBuffer<void>(2), runner.GetInputSize(2));
    ReadFile(path + "/input_beta.bin", fileSize, runner.GetInputBuffer<void>(3), runner.GetInputSize(3));
    INFO_LOG("Set input success");
    return true;
}

bool ProcessOutputData(OpRunner &runner, const std::string path )
{
    WriteFile(path + "/output_z.bin", runner.GetOutputBuffer<void>(0), runner.GetOutputSize(0));
    INFO_LOG("Write output success");
    return true;
}

void DestoryResource()
{
    bool flag = false;
    if (aclrtResetDevice(deviceId) != ACL_SUCCESS) {
        ERROR_LOG("Reset device %d failed", deviceId);
        flag = true;
    }
    INFO_LOG("Reset Device success");
    if (aclFinalize() != ACL_SUCCESS) {
        ERROR_LOG("Finalize acl failed");
        flag = true;
    }
    if (flag) {
        ERROR_LOG("Destory resource failed");
    } else {
        INFO_LOG("Destory resource success");
    }
}

bool InitResource()
{
    std::string output = "../output";
    if (access(output.c_str(), 0) == -1) {
        int ret = mkdir(output.c_str(), 0700);
        if (ret == 0) {
            INFO_LOG("Make output directory successfully");
        }
        else {
            ERROR_LOG("Make output directory fail");
            return false;
        }
    }

    // acl.json is dump or profiling config file
    if (aclInit(NULL) != ACL_SUCCESS) {
        ERROR_LOG("acl init failed");
        return false;
    }

    if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
        ERROR_LOG("Set device failed. deviceId is %d", deviceId);
        (void)aclFinalize();
        return false;
    }
    INFO_LOG("Set device[%d] success", deviceId);

    // runMode is ACL_HOST which represents app is running in host
    // runMode is ACL_DEVICE which represents app is running in device
    aclrtRunMode runMode;
    if (aclrtGetRunMode(&runMode) != ACL_SUCCESS) {
        ERROR_LOG("Get run mode failed");
        DestoryResource();
        return false;
    }
    g_isDevice = (runMode == ACL_DEVICE);
    INFO_LOG("Get RunMode[%d] success", runMode);

    return true;
}

bool RunOp(int m, int k, aclDataType type, const std::string path)
{
    // create op desc
    OperatorDesc opDesc = CreateOpDesc(m, k, type);

    // create Runner
    OpRunner opRunner(&opDesc);
    if (!opRunner.Init()) {
        ERROR_LOG("Init OpRunner failed");
        return false;
    }

    // Load inputs
    if (!SetInputData(opRunner, path)) {
        ERROR_LOG("Set input data failed");
        return false;
    }

    // Run op
    if (!opRunner.RunOp()) {
        ERROR_LOG("Run op failed");
        return false;
    }

    // process output data
    if (!ProcessOutputData(opRunner, path)) {
        ERROR_LOG("Process output data failed");
        return false;
    }

    INFO_LOG("Run op success");
    return true;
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

//字符串分割函数
std::vector<std::string> split(std::string str, std::string pattern)
{
    std::string::size_type pos;
    std::vector<std::string> result;
    str += pattern;//扩展字符串以方便操作
    int size = str.size();
    for (int i = 0; i < size; i++)
    {
        pos = str.find(pattern, i);
        if (pos < size)
        {
            std::string s = str.substr(i, pos - i);
            result.push_back(s);
            i = pos + pattern.size() - 1;
        }
    }
    return result;
}

int main(int argc, char **argv)
{
    // 参数解析
    ArgsParser::s_parser.add("path", {"-p", "--path"}, true, "path");
    ArgsParser::s_parser.parse(argc, argv);

    std::string case_path{"../case/case1"};
    if (ArgsParser::s_parser.isSet("path"))
    {
        case_path = ArgsParser::s_parser.getValueAsString("path", "../case/case1");
    }
    std::cout << "test case: " << case_path << std::endl;
    std::string param_str{};
    std::fstream param_file(case_path + "/param.bin", std::ios::in | std::ios::binary);
    if (!param_file) {
        std::cout << "Fail to open" + case_path + "/param.bin" << std::endl;
        exit(EXIT_FAILURE);
    }
    std::getline(param_file, param_str);
    param_file.close();
    
    std::string pattern{' '};
    auto params = split(param_str, pattern);
    std::cout << "case param: " << param_str << std::endl;
    int m = std::stoll(params[0]);
    int k = std::stoll(params[1]);
    int dtype = std::stoll(params[2]);
    aclDataType acl_dtype = convertC10TypeToAclType(dtype);
    // 
    if (!InitResource()) {
        ERROR_LOG("Init resource failed");
        return FAILED;
    }
    INFO_LOG("Init resource success");

    if (!RunOp(m, k, acl_dtype, case_path)) {
        DestoryResource();
        return FAILED;
    }

    DestoryResource();

    return SUCCESS;
}

