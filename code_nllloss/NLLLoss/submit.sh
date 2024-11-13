
#需要追加命令如下
#!/bin/bash
timestamp=$(date +%s)
fileName=nll_loss_${timestamp}.zip  # 需要赛题编制人指定，这个是打包的文件名称；
targetDir=/work/mount/user # 固定目录，线上会自动挂载该目录；

zip $fileName op_source/op_host/nll_loss.cpp op_source/op_host/nll_loss_tiling.h op_source/op_kernel/nll_loss.cpp;
cp $fileName $targetDir;

#需要追加命令如下
curl -H "Authorization: Bearer $MODELING_TOKEN" "https://huiju.ctyun.cn/mlp/task/codePackage/getUploadUrl?uploadFile=$fileName" | awk -F "data" '{print $2}' | awk -F "\"" '{print $3}' 
