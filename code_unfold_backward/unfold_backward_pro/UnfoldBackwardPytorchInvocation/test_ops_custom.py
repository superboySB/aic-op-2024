import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

class TestUnfoldBackward(TestCase):
    def test_unfoldbackward_case1(self):
        shape = [32, 9, 511]
        x = torch.rand(shape, device='cpu', dtype=torch.float32)
        out = torch.ops.aten.unfold_backward(x, [x.shape[0], 630] , 1, 511, 127)
        # print(out)
        # print(out.shape)
        
        x_npu = x.npu()
        out_npu = torch.ops.aten.unfold_backward(x_npu, [x_npu.shape[0], 630] , 1, 511, 127)
        # print(out_npu)
        # print(out_npu.shape)
        self.assertRtolEqual(out, out_npu, prec = 1e-4)

        
    def test_unfoldbackward_case2(self):
        shape = [16, 9, 512]
        x = torch.rand(shape, device='cpu', dtype=torch.float32)
        out = torch.ops.aten.unfold_backward(x, [1, x.shape[1]] , 0, 512, 128)
        # print(out)
        # print(out.shape)
        
        x_npu = x.npu()
        out_npu = torch.ops.aten.unfold_backward(x_npu, [1, x_npu.shape[1]] , 0, 512, 128)
        # print(out_npu)
        print(out_npu.shape)
        self.assertRtolEqual(out, out_npu, prec = 1e-4)
        
        
    def test_unfoldbackward_case3(self):
        shape = [1, 27, 1024]
        x = torch.rand(shape, device='cpu', dtype=torch.float32)
        x = x * 200 - 100
        x = x.to(torch.int64)
        out = torch.ops.aten.unfold_backward(x, [x.shape[0], 318] , 1, 1024, 64)
        # print(out)
        # print(out.shape)
        
        x_npu = x.npu()
        out_npu = torch.ops.aten.unfold_backward(x_npu, [x_npu.shape[0], 318] , 1, 1024, 64)
        # print(out_npu)
        print(out_npu.shape)
        self.assertRtolEqual(out, out_npu)
        
    def test_unfoldbackward_case4(self):
        shape = [3, 32, 6400]
        x = torch.rand(shape, device='cpu', dtype=torch.float32)
        x = x * 200 - 100
        x = x.to(torch.int32)
        out = torch.ops.aten.unfold_backward(x, [x.shape[0], 5120] , 1, 6400, 1600)
        # print(out)
        # print(out.shape)
        
        x_npu = x.npu()
        out_npu = torch.ops.aten.unfold_backward(x_npu, [x_npu.shape[0], 5120] , 1, 6400, 1600)
        # print(out_npu)
        print(out_npu.shape)
        self.assertRtolEqual(out, out_npu)
        
    def test_unfoldbackward_case5(self):
        shape = [1, 16, 64]
        x = torch.rand(shape, device='cpu', dtype=torch.float16)
        out = torch.ops.aten.unfold_backward(x, [x.shape[0], 200] , 1, 64, 16)
        # print(out)
        # print(out.shape)
        
        x_npu = x.npu()
        out_npu = torch.ops.aten.unfold_backward(x_npu, [x_npu.shape[0], 200] , 1, 64, 16)
        # print(out_npu)
        # print(out_npu.shape)
        self.assertRtolEqual(out, out_npu, prec = 1e-3)
        
        
if __name__ == "__main__":
    run_tests()

