# edu-assistant

一个面向少儿 C++ 编程考试 GESP 的出题助手项目。

## 目标
- **基座模型**: `Qwen/Qwen2.5-Coder-3B-Instruct`
- **微调数据**: 使用本仓库 `data/` 目录下的数据集进行指令微调（SFT），让模型更贴合少儿 C++ GESP 考试出题风格，能生成更接近真题的模拟测试题（选择题、判断题、应用题等）。

## 数据集
- 将经过清洗与对齐的指令数据放置在 `data/` 目录，例如 `data/level04-instruct.jsonl`（字段包含：`instruction`、`response`）。

## 使用流程

### 1) 微调（ft.py）
使用 LoRA + 8bit 量化进行 SFT 训练，默认数据路径为 `data/level04-instruct.jsonl`，输出到 `models_ft/final_model`。

```sh
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A         3564385      C   /usr/local/bin/ollama                  5424MiB |
|    0   N/A  N/A         3574944      C   /usr/local/bin/ollama                  7684MiB |
|    1   N/A  N/A         3566223      C   /usr/local/bin/ollama                 10700MiB |
|    1   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8652MiB |
|    2   N/A  N/A         3569691      C   /usr/local/bin/ollama                 21578MiB |
|    3   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8744MiB |
|    4   N/A  N/A         1197162      C   python                                 9552MiB |
|    4   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8218MiB |
|    5   N/A  N/A         1197162      C   python                                 2736MiB |
|    5   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8218MiB |
|    6   N/A  N/A         1197162      C   python                                 2736MiB |
|    6   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8218MiB |
|    7   N/A  N/A         1197162      C   python                                 3136MiB |
|    7   N/A  N/A         3574944      C   /usr/local/bin/ollama                  7684MiB |
+-----------------------------------------------------------------------------------------+
```

我的环境有8块 RTX 3090 显卡，每一块卡都有任务在运行，其中后4张卡每张卡大概12-14GB显存可用。可以根据自己的资源环境进行调整。

```sh
CUDA_VISIBLE_DEVICES=4,5,6,7 python ft.py
```

### 2) 合并模型（merge.py）
将 LoRA 适配器权重合并回完整模型，便于部署（无需额外加载适配器）。


```sh
CUDA_VISIBLE_DEVICES=4,5,6,7 python merge.py
```

尝试了多组超参数，从微调脚本打印日志看，第二组效果最好（`models_ft_run2/final_model`）


### 3) 部署（vLLM，OpenAI 接口）
使用 vLLM 以 OpenAI 兼容接口提供服务：

```sh
CUDA_VISIBLE_DEVICES=7 \
vllm serve models_ft_run2/merged_model \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.6
```

```sh
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A         3564385      C   /usr/local/bin/ollama                  5424MiB |
|    0   N/A  N/A         3574944      C   /usr/local/bin/ollama                  7684MiB |
|    1   N/A  N/A         3566223      C   /usr/local/bin/ollama                 10700MiB |
|    1   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8652MiB |
|    2   N/A  N/A         3569691      C   /usr/local/bin/ollama                 21578MiB |
|    3   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8744MiB |
|    4   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8218MiB |
|    5   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8218MiB |
|    6   N/A  N/A         3574944      C   /usr/local/bin/ollama                  8218MiB |
|    7   N/A  N/A         1414174      C   VLLM::EngineCore                      15262MiB |
|    7   N/A  N/A         3574944      C   /usr/local/bin/ollama                  7684MiB |
+-----------------------------------------------------------------------------------------+
```

### 4) 生成题目（gen.py）
示例脚本通过 OpenAI 兼容接口请求模型，按 Qwen Instruct 格式构造 `messages` 并生成题目：

```sh
python gen.py
```

脚本参数：
- `API_URL` 指向服务器
- `MODEL_NAME` 为合并后的目录名，例如 `models_ft_run2/merged_model`

生成效果

- 单选题：

prompt：请生成一道关于 C++ 二维数组的单选题。

多次生成，结果如下：

```sh
Sending request to http://localhost:8000/v1/chat/completions...

--- 模型生成结果 ---
下列对二维数组的描述中,正确的是()。

A. 二维数组是行优先存储的
B. 二维数组可以看作是多个一维数组的组合
C. 二维数组的每个元素都占用一个连续的内存单元
D. 二维数组的大小必须在声明时指定
--------------------
```

```sh
Sending request to http://localhost:8000/v1/chat/completions...

--- 模型生成结果 ---
下列代码中,()是二维数组的正确定义。

A. int arr[3][2];
B. int arr[2][3];
C. int arr[3,2];
D. int arr[2,3];
--------------------
```

```sh
Sending request to http://localhost:8000/v1/chat/completions...

--- 模型生成结果 ---
以下C++代码中,数组`arr`的行数和列数分别为()。

int arr[2][3];

A. 1, 2
B. 1, 3
C. 2, 1
D. 2, 3
--------------------
```


- 编程题：

prompt：请生成一道关于 C++ 二维数组的编程应用题。包含题目名称，题目描述，输入格式，输出格式，输入示例，输出示例

多次生成，结果如下：

```sh
Sending request to http://localhost:8000/v1/chat/completions...

--- 模型生成结果 ---
### 题目名称
**C++二维数组**

### 题目描述
小明最近迷上了二维数组。今天，他有一个 $n\times m$ 的整数数组，他想将它转置成 $m\times n$ 的数组。小明想让你帮他完成这个任务。

### 输入格式
第一行两个正整数 $n,m$。表示数组的行数和列数。
接下来 $n$ 行，每行 $m$ 个整数，表示数组中的元素。

### 输出格式
输出 $m$ 行，每行 $n$ 个整数，表示转置后的数组。

### 输入示例

2 3
1 2 3
4 5 6

### 输出示例

1 4
2 5
3 6
--------------------
```

```sh
Sending request to http://localhost:8000/v1/chat/completions...

--- 模型生成结果 ---
### 问题名称
二维数组

### 题目描述
给定一个 $n \times m$ 的整数矩阵 $A$，其中 $1 \le n, m \le 10^2$。对于每个 $i$，第 $i$ 行的元素按递增顺序排列。请你计算出矩阵中所有元素的和。

### 输入格式
第一行，两个整数 $n$ 和 $m$。
接下来 $n$ 行，每行 $m$ 个整数，表示矩阵 $A$ 中的元素。

### 输出格式
一行，一个整数，表示矩阵中所有元素的和。

### 输入示例

3 4
1 3 5 7
2 4 6 8
9 10 11 12

### 输出示例

120
--------------------
```

可以看出，生成的第二道编程题目的输出示例是错误的。





## 提示
- 这是一个通用的微调步骤，可根据自己需求进行调整微调内容
- **预处理微调数据非常重要，直接关系到生成质量**
- **LLM生成的内容可能存在错误，所以不能全信，你需要自己检查一下**。