#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

check_status() {
    if [ $? -ne 0 ]; then
        echo "run failure"
        exit 1
    fi
}

mkdir -p prof_output/*
rm -r prof_output/*

./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case1/
check_status
python3 case/case1/verify_result.py case/case1/output/grad_out.bin case/case1/output/result.bin
check_status
msprof op --application="./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case1/" --kernel-name=UnfoldBackward --output=./prof_output --launch-skip-before-match=1 --launch-count=1
check_status

./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case2/
check_status
python3 case/case2/verify_result.py case/case2/output/grad_out.bin case/case2/output/result.bin
check_status
msprof op --application="./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case1/" --kernel-name=UnfoldBackward --output=./prof_output --launch-skip-before-match=1 --launch-count=1
check_status

./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case3/
check_status
python3 case/case3/verify_result.py case/case3/output/grad_out.bin case/case3/output/result.bin
check_status
msprof op --application="./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case1/" --kernel-name=UnfoldBackward --output=./prof_output --launch-skip-before-match=1 --launch-count=1
check_status

./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case4/
check_status
python3 case/case4/verify_result.py case/case4/output/grad_out.bin case/case4/output/result.bin
check_status
msprof op --application="./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case1/" --kernel-name=UnfoldBackward --output=./prof_output --launch-skip-before-match=1 --launch-count=1
check_status

./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case5/
check_status
python3 case/case5/verify_result.py case/case5/output/grad_out.bin case/case5/output/result.bin
check_status
msprof op --application="./build/UnfoldBackwardAclNNInvocation/unfold_backward_kernel_test -p ./case/case1/" --kernel-name=UnfoldBackward --output=./prof_output --launch-skip-before-match=1 --launch-count=1
check_status

echo "Check Accuracy Success!"

python3 scripts/calc_score.py
check_status

rm case/case1/output/result.bin
rm case/case2/output/result.bin
rm case/case3/output/result.bin
rm case/case4/output/result.bin
rm case/case5/output/result.bin