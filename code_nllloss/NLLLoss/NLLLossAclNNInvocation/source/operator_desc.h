/**
 * @file operator_desc.h
 *
 * Copyright (C) 2023-2024. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#ifndef OPERATOR_DESC_H
#define OPERATOR_DESC_H
/*
#include <string>
#include <vector>

#include "acl/acl.h"
*/

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "common.h"
#include "operator_desc.h"
/**
 * Op description
 */
class OperatorDesc {
public:
    /**
     * Constructor
     */
    explicit OperatorDesc();

    /**
     * Destructor
     */
    virtual ~OperatorDesc();

    /**
     * Add an input tensor description
     * @param [in] dataType: data type
     * @param [in] numDims: number of dims
     * @param [in] dims: dims
     * @param [in] format: format
     * @return OperatorDesc
     */
    OperatorDesc &AddInputTensorDesc(aclDataType dataType, int numDims, const int64_t *dims, aclFormat format);

    /**
     * Add an output tensor description
     * @param [in] dataType: data type
     * @param [in] numDims: number of dims
     * @param [in] dims: dims
     * @param [in] format: format
     * @return OperatorDesc
     */
    OperatorDesc &AddOutputTensorDesc(aclDataType dataType, int numDims, const int64_t *dims, aclFormat format);
    void Profile(); 
    std::string opType;
    char* reduction;
    int ignore_index;
    aclDataType dtype = ACL_INT64;
    std::vector<aclTensorDesc *> inputDesc;
    std::vector<aclTensorDesc *> outputDesc;
};

#endif // OPERATOR_DESC_H
