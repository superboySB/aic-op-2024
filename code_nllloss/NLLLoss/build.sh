#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

check_status() {
    if [ $? -ne 0 ]; then
        echo "compile failure"
        exit 1
    fi
}


mkdir -p build
cd build
cmake .. --preset=default
check_status
make package -j
check_status
./*run
make binary -j
check_status
make package
check_status
./*run