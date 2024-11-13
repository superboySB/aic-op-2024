#!/bin/bash
timestamp=$(date +%s)
fileName=add_layer_${timestamp}.zip  # 需要赛题编制人指定，这个是打包的文件名称；
targetDir=/work/mount/user # 固定目录，线上会自动挂载该目录；
cd /work/code/add_layer_norm_pro;
zip $fileName op_source/op_host/add_layer_norm_custom.cpp op_source/op_host/add_layer_norm_custom_tiling.h op_source/op_kernel/add_layer_norm_custom.cpp;
cp $fileName $targetDir;

#需要追加命令如下
curl -H "Authorization: Bearer $MODELING_TOKEN" "https://huiju.ctyun.cn/mlp/task/codePackage/getUploadUrl?uploadFile=$fileName" | awk -F "data" '{print $2}' | awk -F "\"" '{print $3}' 
