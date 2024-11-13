#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

CURRENT_DIR=$(
    cd $(dirname ${BASH_SOURCE:-$0})
    pwd
)

cd $CURRENT_DIR


check_status() {
    if [ $? -ne 0 ]; then
        echo "compile failure"
        exit 1
    fi
}

# 编译kernel 
cd op_source
check_status
bash build.sh
check_status
./build_out/*run
check_status
cd ..

#编译 acldemo
./AclNNInvocation/build.sh
check_status
