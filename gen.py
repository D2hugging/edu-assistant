import requests
import json

# CUDA_VISIBLE_DEVICES=7 vllm serve models_ft_run2/merged_model --dtype bfloat16 --gpu-memory-utilization 0.6
API_URL = "http://localhost:8000/v1/chat/completions"

MODEL_NAME = "models_ft_run2/merged_model"

# Qwen Instruct 模型采用的对话格式
messages = [
    {
        "role": "system",
        "content": "你是一个专业的 GESP C++ 编程考试辅导助手。请根据用户的要求，生成高质量的 GESP C++ 考试题目。"
    },
    {
        "role": "user",
        "content": "请生成一道关于 C++ 二维数组的单选题"
    }
]

# payload
payload = {
    "model": MODEL_NAME,
    "messages": messages,
    "temperature": 0.7,      # 控制生成结果的随机性
    "max_tokens": 8192,      # 控制生成文本的最大长度
    "stream": False          # 是否以流式方式返回结果
}

headers = {
    "Content-Type": "application/json",
}

print(f"Sending request to {API_URL}...")

try:
    response = requests.post(API_URL, headers=headers, json=payload)
    response.raise_for_status()  # 检查 HTTP 错误

    response_json = response.json()
    # 提取生成的文本内容
    generated_text = response_json['choices'][0]['message']['content']

    print("\n--- 模型生成结果 ---")
    print(generated_text)
    print("--------------------")

except requests.exceptions.RequestException as e:
    print(f"\n请求失败，请检查 vLLM 服务器是否正在运行：{e}")
except (KeyError, IndexError) as e:
    print(f"\n解析响应失败，可能是模型返回了意外的格式：{e}")
    # print("完整响应：", response_json) # 调试时可打印完整响应
