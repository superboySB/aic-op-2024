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
./AclNNInvocation/output/execute_layernorm -p ./case/case0/
check_status
python3 ./case/case0/verify_result.py ./case/case0/golden.bin ./case/case0/output_z.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_layernorm -p ./case/case0/" --output=./prof_output
check_status

# case1
./AclNNInvocation/output/execute_layernorm -p ./case/case1/
check_status
python3 ./case/case1/verify_result.py ./case/case1/golden.bin ./case/case1/output_z.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_layernorm -p ./case/case1/" --output=./prof_output
check_status

# case2
./AclNNInvocation/output/execute_layernorm -p ./case/case2/
check_status
python3 ./case/case2/verify_result.py ./case/case2/golden.bin ./case/case2/output_z.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_layernorm -p ./case/case2/" --output=./prof_output
check_status

# case3
./AclNNInvocation/output/execute_layernorm -p ./case/case3/
check_status
python3 ./case/case3/verify_result.py ./case/case3/golden.bin ./case/case3/output_z.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_layernorm -p ./case/case3/" --output=./prof_output
check_status

# case4
./AclNNInvocation/output/execute_layernorm -p ./case/case4/
check_status
python3 ./case/case4/verify_result.py ./case/case4/golden.bin ./case/case4/output_z.bin
check_status
msprof op --application="./AclNNInvocation/output/execute_layernorm -p ./case/case4/" --output=./prof_output
check_status

echo "Check Accuracy Success!"

python3 scripts/calc_score.py
check_status

rm case/case0/output_z.bin
rm case/case1/output_z.bin
rm case/case2/output_z.bin
rm case/case3/output_z.bin
rm case/case4/output_z.bin