#!/usr/bin/python3
# -*- coding:utf-8 -*-
# Copyright 2022-2023 Huawei Technologies Co., Ltd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu

def gen_golden_data_simple():
    cases = [
        [1024,  1024, torch.float32], # m, k dtype
        [10240, 1024, torch.float32],
        [16384, 1024, torch.float32],
        [10240, 1024, torch.float16],
        [16384, 1024, torch.float16],
    ]
    map_type = {torch.float32:6,
                torch.float64:4,
                torch.float16:5,
                torch.int32:3}
    eps = 1e-5
    dtype = torch.float32
    device = "npu"
    for i,c in enumerate(cases):
        x_shape = (c[0], c[1])
        dtype = c[2]
        x = torch.randn(*x_shape, dtype=dtype, device=device)
        y = torch.randn(*x_shape, dtype=dtype, device=device)
        gamma = nn.Parameter(torch.randn(x_shape[1], dtype=dtype, device=device))
        beta = nn.Parameter(torch.randn(x_shape[1], dtype=dtype, device=device))
        normalized_shape = (x_shape[-1],)
        res = F.layer_norm(x+y, normalized_shape, gamma, beta, eps)
        input_x = x.cpu().detach().numpy()#.astype(np.float32)
        input_y = y.cpu().detach().numpy()#.astype(np.float32)
        input_gamma = gamma.cpu().detach().numpy()#.astype(np.float32)
        input_beta = beta.cpu().detach().numpy()#.astype(np.float32)
        golden = res.cpu().detach().numpy()#.astype(np.float32)
        data_path = "case/case{}".format(i)
        os.system("mkdir -p {}".format(data_path))
        input_x.tofile("{}/input_x.bin".format(data_path))
        input_y.tofile("{}/input_y.bin".format(data_path))
        input_gamma.tofile("{}/input_gamma.bin".format(data_path))
        input_beta.tofile("{}/input_beta.bin".format(data_path))
        golden.tofile("{}/golden.bin".format(data_path))
        # 保存数据维度信息
        param_str = "{} {} {}".format(c[0], c[1], map_type[c[2]])
        with open("{}/param.bin".format(data_path), 'wb') as file:
            file.write(param_str.encode('utf-8'))
if __name__ == "__main__":
    gen_golden_data_simple()

