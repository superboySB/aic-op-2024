#!/usr/bin/python3
# -*- coding:utf-8 -*-
# Copyright 2022-2023 Huawei Technologies Co., Ltd
import numpy as np
import os
import sys

def gen_golden_data_simple(M,N,i):
    
    workspacesize = 16 * 1024 * 1024
    input_a = np.random.uniform(-1, 1, [M*N]).astype(np.float32)
    workspace = np.zeros([workspacesize]).astype(np.float32)
    golden = 0.02 * input_a
    golden = np.tanh(golden)
    golden = 50.0 * golden
    data_path = "case/case{}".format(i)
    os.system("mkdir -p {}/input".format(data_path))
    os.system("mkdir -p {}/output".format(data_path))
    input_a.tofile("{}/input/x_gm.bin".format(data_path))
    workspace.tofile("{}/input/workspace.bin".format(data_path))
    golden.tofile("{}/output/golden.bin".format(data_path))
    # 保存数据维度信息
    param_str = "{} {}".format(M, N)
    with open("{}/input/param.bin".format(data_path), 'wb') as file:
        file.write(param_str.encode('utf-8'))

if __name__ == "__main__":
    gen_golden_data_simple(512, 1024, 0)
    gen_golden_data_simple(2048, 2048, 1)
    gen_golden_data_simple(16384, 512, 2)
    gen_golden_data_simple(4096, 4096, 3)
    gen_golden_data_simple(8192, 8192, 4)
