# -*- coding: utf-8 -*-
"""
2_提问.py
──────────────────────────────────────────────
功能：向"年报问答系统"提问。整个流程就是 RAG 的三步：

     1. 把你的问题也转成向量
     2. 找出年报里和问题"意思最接近"的几段（检索）
     3. 把这几个段落 + 你的问题一起交给 DeepSeek，让它照着原文回答

用法（在命令行运行，会提示你输入问题）：
    py 2_提问.py
"""

import os
import json
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

INDEX_DIR = "index"   # 1_准备数据.py 生成的结果
TOP_K = 4             # 每次检索找几段最相关的

# 嵌入服务（硅基流动）：把问题变成向量
embed_client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# 对话服务（DeepSeek）：生成回答
chat_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)
CHAT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


def cosine_similarity(a, b):
    """计算两个向量的余弦相似度（值越大，表示意思越接近）。"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)


def load_index():
    """加载之前保存好的段落和向量。"""
    with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(os.path.join(INDEX_DIR, "vectors.npy"))
    return chunks, vectors


def retrieve(question, chunks, vectors, top_k=TOP_K):
    """检索：返回和问题最相关的 top_k 段，以及各自的相似度分数。"""
    qv = embed_client.embeddings.create(
        model=EMBEDDING_MODEL, input=[question]
    ).data[0].embedding

    scores = [cosine_similarity(qv, v) for v in vectors]
    top_idx = np.argsort(scores)[::-1][:top_k]  # 分数从高到低，取前 top_k 个
    return [(chunks[i], scores[i]) for i in top_idx]


def ask(question):
    """完整问答：检索 → 交给大模型生成回答。返回 (回答文本, 参考片段列表)。"""
    chunks, vectors = load_index()
    top_chunks = retrieve(question, chunks, vectors)

    # 把检索到的几段拼在一起，作为"资料"喂给大模型
    context = "\n\n".join(
        [f"[资料{i + 1}]\n{c}" for i, (c, _) in enumerate(top_chunks)]
    )

    prompt = f"""你是一个金融分析师助手。请根据下面的年报资料，用中文回答用户的问题。

要求：
1. 只根据提供的资料回答，不要编造资料里没有的内容。
2. 如果资料里没有答案，请直接说"年报中没有找到相关信息"。
3. 回答尽量简洁，涉及数字时给出具体数字和单位。

【年报资料】
{context}

【用户问题】
{question}
"""

    resp = chat_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是一个专业的金融分析师助手，擅长阅读和分析上市公司年报。",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,  # 低一点，让回答更稳定、少编造
    )

    answer = resp.choices[0].message.content
    return answer, top_chunks


def main():
    question = input("请输入你的问题（例如：2023年公司净利润是多少？）：\n")
    print("\n正在查找年报并生成回答，请稍候...\n")

    answer, sources = ask(question)

    print("=" * 60)
    print("【回答】")
    print(answer)
    print("=" * 60)
    print("\n【参考的年报片段】（答案的依据，面试时可以展示「可溯源」）")
    for i, (c, s) in enumerate(sources):
        print(f"\n--- 片段{i + 1}（相似度 {s:.3f}）---")
        print(c[:150] + "...")


if __name__ == "__main__":
    main()
