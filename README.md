# CoT-RAG协同推理系统 - 盘古模型NPU版本

## 概述

CoT-RAG协同推理系统是一个基于盘古大模型的思维链（Chain-of-Thought）与检索增强生成（RAG）协同推理系统，专门为华为昇腾NPU硬件优化设计。该系统结合了深度推理能力和知识检索增强，提供高质量的智能问答服务。

## 系统特点

- **CoT-RAG协同机制**: 结合思维链推理与检索增强生成的深度协同
- **NPU硬件优化**: 专为华为昇腾NPU平台优化
- **智能推理流程**: 多阶段推理过程，包括思维链生成、节点分析、知识检索和增强
- **模块化架构**: 高内聚、低耦合的组件设计，便于维护和扩展
- **流式交互界面**: 实时显示推理过程，提供沉浸式用户体验

## 环境准备

### 使用Docker环境（推荐）

1. 启动Docker容器

运行以下命令拉起Docker容器：

```bash
bash run_docker.sh
```

2. run_docker.sh 内容说明

run_docker.sh 脚本内容如下，您可以根据实际情况调整设备映射：

```bash
docker run -it --net=host \
--name vllm-ascend-pangu \
--device /dev/davinci0 \    # 可根据实际情况进行调整
--device /dev/davinci1 \
--device /dev/davinci2 \
--device /dev/davinci3 \
--device /dev/davinci_manager \
--device /dev/devmm_svm \
--device /dev/hisi_hdc \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /opt/pangu:/opt/pangu \
e9133061a66c /bin/bash
```

注意: 请根据实际NPU设备数量调整 --device 映射。当前示例映射了4张卡（davinci0-3）。

3. 设置环境变量

在Docker容器或Conda环境中，设置以下环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

## 环境要求

### 硬件环境

- 华为昇腾NPU设备（如Atlas 800/300系列）


### 软件环境

- 操作系统：EulerOS/CentOS或兼容Linux发行版
- Python: 3.8+
- PyTorch: 2.5.1+
- PyTorch-NPU: 2.5.1.post1+
- Transformers: 4.53.2+

### 模型要求

- 盘古Embedded-1B-V1.1模型文件（预置于/opt/pangu/openPangu-Embedded-1B-V1.1）

## 快速开始

1. 安装依赖

在Docker容器或Conda环境中安装依赖：

```bash
pip install torch torch_npu transformers jieba
```

2. 配置系统

系统配置位于ConfigManager类中，您可以根据需要调整以下参数：

```python
# 模型路径配置
MODEL_CONFIG = {
    'model_path': "/opt/pangu/openPangu-Embedded-1B-V1.1",
    'device': "npu:1"  # 根据实际NPU设备编号调整
}

# 生成参数配置
GENERATION_CONFIG = {
    'COT_MAX_TOKENS': 600,          # 思维链最大长度
    'COT_TEMPERATURE': 0.6,         # 思维链生成温度
    'ENHANCEMENT_MAX_TOKENS': 300,  # 增强内容最大长度
    'FINAL_ANSWER_MAX_TOKENS': 800, # 最终答案最大长度
    'MAX_REASONING_NODES': 3,       # 最大推理节点数
    'FINAL_ANSWER_MIN_LENGTH': 200, # 最终答案最小长度
    'MIN_NODE_CONTENT_LENGTH': 30   # 节点内容最小长度
}
```

3. 运行系统

```bash
python pangu_rat_docker.py
```

## 系统架构

```text
CoT-RAG协同推理系统
├── 配置管理层 (ConfigManager)
├── 模型管理层 (ModelManager)
├── 推理引擎层 (CoTRagReasoningEngine)
│   ├── 思维链生成器 (ChainOfThoughtGenerator)
│   ├── 推理节点分析器 (ReasoningNodeAnalyzer)
│   ├── 检索增强系统 (RetrievalEnhancementSystem)
│   └── 协同增强系统 (SynergyEnhancementSystem)
├── 内容处理层 (ContentCondenser)
├── 文本处理层 (ChineseTextProcessor)
├── 输出管理层 (StreamOutputManager)
└── 异步处理层 (AsyncProcessor)
```

## 核心功能模块

1. **思维链生成器 (ChainOfThoughtGenerator)**
   - 生成详细的思维链推理过程
   - 结构化的问题分析和逻辑推导
   - 支持多步骤推理框架

2. **推理节点分析器 (ReasoningNodeAnalyzer)**
   - 自动提取思维链中的关键推理节点
   - 节点类型识别（问题分析、概念定义、逻辑推理、结论总结）
   - 智能查询生成用于知识检索

3. **检索增强系统 (RetrievalEnhancementSystem)**
   - 基于检索的知识补充
   - 动态知识库管理
   - 上下文相关的信息检索

4. **协同增强系统 (SynergyEnhancementSystem)**
   - 知识注入与推理融合
   - 节点级别的深度增强
   - 保持推理连贯性的同时提升准确性

## 推理流程

系统采用四阶段推理流程：

1. **思维链生成阶段**: 生成初步的思维链推理过程
2. **节点分析阶段**: 提取关键推理节点并分析
3. **检索增强阶段**: 为每个节点检索相关知识并进行增强
4. **答案重构阶段**: 基于增强后的节点重构最终答案

## 性能特点

- **推理深度**: 多级增强推理，确保答案质量
- **响应速度**: NPU加速推理，快速响应
- **内容质量**: 智能浓缩与增强，避免信息冗余
- **用户体验**: 流式输出，实时显示推理过程
