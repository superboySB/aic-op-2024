#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

check_status() {
    if [ $? -ne 0 ]; then
        echo "run failure"
        exit 1
    fi
}

if [ -d prof_output ]; then
    rm -rf prof_output
fi

mkdir -p prof_output

# case0
./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case0/
check_status
python3 verify_result.py ./case/case0/output/golden.bin ./case/case0/output/output.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case0/" --output=./prof_output
check_status

# case1
./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case1/
check_status
python3 verify_result.py ./case/case1/output/golden.bin ./case/case1/output/output.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case1/" --output=./prof_output
check_status

# case2
./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case2/
check_status
python3 verify_result.py ./case/case2/output/golden.bin ./case/case2/output/output.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case2/" --output=./prof_output
check_status

# case3
./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case3/
check_status
python3 verify_result.py ./case/case3/output/golden.bin ./case/case3/output/output.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case3/" --output=./prof_output
check_status

# case4
./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case4/
check_status
python3 verify_result.py ./case/case4/output/golden.bin ./case/case4/output/output.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_soft_capping_forward_op -p ./case/case4/" --output=./prof_output
check_status

echo "Check Accuracy Success!"

python3 scripts/calc_score.py
check_status

rm case/case0/output/output.bin
rm case/case1/output/output.bin
rm case/case2/output/output.bin
rm case/case3/output/output.bin
rm case/case4/output/output.bin

