# -*- coding: utf-8 -*-
"""
app.py
──────────────────────────────────────────────
功能：年报问答系统的「网页界面」。

运行（在命令行输入下面这行，会自动在浏览器打开）：
    py -m streamlit run app.py
"""

import os
import json
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ================== 配置 ==================
INDEX_DIR = "index"   # 1_准备数据.py 生成的结果
TOP_K = 4             # 每次检索找几段最相关的
# ===========================================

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


@st.cache_resource
def load_index():
    """加载年报的段落和向量（只加载一次，用缓存加速）。"""
    with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(os.path.join(INDEX_DIR, "vectors.npy"))
    return chunks, vectors


def cosine_similarity(a, b):
    """两个向量的余弦相似度（越大越相似）。"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)


def retrieve(question, chunks, vectors, top_k=TOP_K):
    """检索：找出和问题最相关的几段。"""
    qv = embed_client.embeddings.create(
        model=EMBEDDING_MODEL, input=[question]
    ).data[0].embedding
    scores = [cosine_similarity(qv, v) for v in vectors]
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in top_idx]


def ask(question):
    """完整问答：检索 → 大模型生成回答。"""
    chunks, vectors = load_index()
    top_chunks = retrieve(question, chunks, vectors)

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
        temperature=0.3,
    )
    return resp.choices[0].message.content, top_chunks


# ================== 网页界面 ==================
st.set_page_config(page_title="年报智能问答", page_icon="📊", layout="wide")

st.title("📊 上市公司年报智能问答")
st.caption("基于 RAG（检索增强生成）技术 · 数据源：贵州茅台 2023 年年度报告")

# 侧边栏：示例问题
with st.sidebar:
    st.header("💡 试试这些问题")
    examples = [
        "2023年公司净利润是多少？",
        "公司主营业务是什么？",
        "2023年营业收入同比增长多少？",
        "公司面临的主要风险有哪些？",
        "公司2023年的分红方案是什么？",
    ]
    for e in examples:
        if st.button(e, use_container_width=True):
            st.session_state["pending_question"] = e

    st.divider()
    st.markdown(
        "**原理**：年报切块 → 向量化 → 检索最相关段落 → 交给大模型照着原文回答。"
    )

# 初始化聊天记录
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# 处理侧边栏点选的示例问题
if "pending_question" in st.session_state and st.session_state["pending_question"]:
    q = st.session_state.pop("pending_question")
    st.session_state["messages"].append({"role": "user", "content": q})
    with st.spinner("正在检索年报并生成回答..."):
        answer, sources = ask(q)
    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )

# 显示历史对话
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📎 查看答案依据（年报原文片段）"):
                for i, (c, s) in enumerate(msg["sources"]):
                    st.markdown(f"**片段 {i + 1}**（相似度 {s:.3f}）")
                    st.text(c[:300] + "...")

# 底部输入框
if question := st.chat_input("输入你的问题，例如：2023年毛利率是多少？"):
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("正在检索年报并生成回答..."):
            answer, sources = ask(question)
        st.write(answer)
        with st.expander("📎 查看答案依据（年报原文片段）"):
            for i, (c, s) in enumerate(sources):
                st.markdown(f"**片段 {i + 1}**（相似度 {s:.3f}）")
                st.text(c[:300] + "...")
    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
