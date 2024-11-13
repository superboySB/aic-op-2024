#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
rm -f result.json

check_status() {
    if [ $? -ne 0 ]; then
        echo "compile failure"
        exit 1
    fi
}

check_status_case() {
    if [ $? -ne 0 ]; then
        echo "case failure"
        exit 1
    fi
}

bash build.sh
check_status
bash check_case.sh
check_status_case