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
if [ -d build ]; then
    rm -rf build
fi
mkdir -p build
cd build
cmake .. --preset=default
check_status
make package -j
check_status
./*run
check_status
make binary -j
check_status
make package
check_status
./*run
check_status

# 编译 acldemo
cd $CURRENT_DIR
./AclNNInvocation/build.sh

