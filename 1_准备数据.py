# -*- coding: utf-8 -*-
"""
1_准备数据.py
──────────────────────────────────────────────
功能：把一份年报 PDF 读进来 → 切成一小段一小段 → 每段转成"向量"
     （一串代表含义的数字）→ 保存到本地 index 文件夹。

为什么要保存？因为"转向量"要调用 API，比较慢。保存一次之后，
后面提问就不用重复计算了。

用法（在命令行运行）：
    py 1_准备数据.py
"""

import os
import json
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

# 读取 .env 文件里的配置（API key 等）
load_dotenv()

# ================== 配置区（按需修改） ==================
PDF_PATH = "年报.pdf"     # 你的年报文件名（放在本文件夹里）
INDEX_DIR = "index"       # 结果保存到哪个文件夹
CHUNK_SIZE = 500          # 每段多少字
OVERLAP = 50              # 相邻两段重叠多少字（防止关键句子被切断）
# =======================================================

# 连接"嵌入"服务（硅基流动）：负责把文字变成向量
embed_client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")


def read_pdf(path: str) -> str:
    """读取 PDF 的全部文字。"""
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text


def split_text(text: str, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """把长文本切成一小段一小段。"""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def embed_batch(texts):
    """把一批文本转成向量，返回向量列表。"""
    resp = embed_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def main():
    # 1. 读 PDF
    print(f"正在读取 PDF：{PDF_PATH} ...")
    full_text = read_pdf(PDF_PATH)
    print(f"共读到 {len(full_text)} 个字")

    # 2. 切成小段
    chunks = split_text(full_text)
    print(f"切成 {len(chunks)} 段")

    # 3. 每段转成向量（分批处理，避免一次发太多）
    print("正在把每段转成向量（这一步要调用 API，可能需要几十秒）...")
    vectors = []
    batch = 16
    for i in range(0, len(chunks), batch):
        vec = embed_batch(chunks[i : i + batch])
        vectors.extend(vec)
        done = min(i + batch, len(chunks))
        print(f"  进度：{done}/{len(chunks)}")

    vectors = np.array(vectors)

    # 4. 保存到本地
    os.makedirs(INDEX_DIR, exist_ok=True)
    with open(os.path.join(INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    np.save(os.path.join(INDEX_DIR, "vectors.npy"), vectors)
    print(f"完成！结果已保存到 {INDEX_DIR} 文件夹。现在可以运行 2_提问.py 了。")


if __name__ == "__main__":
    main()
