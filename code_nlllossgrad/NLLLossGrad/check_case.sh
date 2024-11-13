#!/bin/bashcheck_status
source /usr/local/Ascend/ascend-toolkit/set_env.sh

check_status() {
    if [ $? -ne 0 ]; then
        echo "run failure"
    fi
}

mkdir -p prof_output/*
rm -r prof_output/*

true > ../result.json

echo "{" >> ../result.json
sed -i '1a\}' ../result.json



score=0

for i in {1..5}
do
    if [ $i -gt 1 ];then
    str=","
    fi
    timeout 30 ./build/NLLLossGradAclNNInvocation/nll_loss_grad_kernel_test -p ./case/case$i/
    check_status
    ret=`python3 case/case$i/verify_result.py case/case$i/output/output_y.bin case/case$i/output/golden.bin `
    echo $ret
    if [ "x$ret" == "xtest pass" ]; then
        score=$[$score+20]
        mkdir -p ./prof_output/case$i/
        msprof op --application="./build/NLLLossGradAclNNInvocation/nll_loss_grad_kernel_test -p ./case/case$i/" --kernel-name=NLLLossGrad --output=./prof_output/case$i/ --launch-skip-before-match=1 --launch-count=1
        time_use=`python3 scripts/get_time.py case$i`
        sed -i "1 a \"case${i}\" :  ${time_use}${str}" ../result.json
        check_status
    else
        sed -i '1 a "'"case${i}"'" :  -1'"${str}"'' ../result.json
    fi
done
sed -i "1 a \"score\" : ${score}," ../result.json


rm case/case1/output/output_y.bin
rm case/case2/output/output_y.bin
rm case/case3/output/output_y.bin
rm case/case4/output/output_y.bin
rm case/case5/output/output_y.bin
