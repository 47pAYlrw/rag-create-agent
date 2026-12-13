"""
RAG 全链路 + 接 create_agent（12-10 / 12-11 课程）

链路：
    加载 UnstructuredWordDocumentLoader(mode="paged")
    → 清洗 jionlp.clean_text
    → 分块 RecursiveCharacterTextSplitter(500/75)
    → embedding Ollama qwen3-embedding:0.6b
    → Milvus 向量库（本地 127.0.0.1:19530，collection travel_knowledge_base）
    → as_retriever(k=2) → create_retriever_tool
    → create_agent（工具 = 检索器）

运行：
    uv run rag_agent.py           # 重建向量库 + 检索测试 + agent 测试
    uv run rag_agent.py --query   # 只查询（库已建好）
"""

import sys

import jionlp as jio
from langchain.agents import create_agent
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_core.documents import Document
from langchain_core.tools.retriever import create_retriever_tool
from langchain_milvus import Milvus
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


OLLAMA_BASE = "http://127.0.0.1:11434"
MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION = "travel_knowledge_base"
DOC_PATH = "data/峨眉山讲解词.docx"

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", base_url=OLLAMA_BASE)


def load_and_clean() -> list[Document]:
    """加载 Word（paged 按页）并用 jionlp 清洗"""
    loader = UnstructuredWordDocumentLoader(DOC_PATH, mode="paged")
    data = loader.load()

    cleaned = []
    for doc in data:
        cleaned.append(
            Document(
                page_content=jio.clean_text(doc.page_content),
                metadata=doc.metadata,
            )
        )
    print(f"[加载] {len(data)} 段 -> 清洗后 {len(cleaned)} 段")
    return cleaned


def split_docs(cleaned: list[Document]) -> list[Document]:
    """分块：chunk_size=500，overlap=75（课程参数）"""
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],
        chunk_size=500,
        chunk_overlap=75,
        length_function=len,
    )
    chunks = splitter.split_documents(cleaned)
    print(f"[分块] {len(chunks)} 块")
    return chunks


def build_store(chunks: list[Document]) -> Milvus:
    """写进 Milvus（drop_old=True 本地重建）"""
    store = Milvus.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection_args={"uri": MILVUS_URI},
        collection_name=COLLECTION,
        drop_old=True,
        enable_dynamic_field=True,
    )
    print("[向量库] 写入完成")
    return store


def load_store() -> Milvus:
    return Milvus(
        embedding_function=embeddings,
        connection_args={"uri": MILVUS_URI},
        collection_name=COLLECTION,
    )


def run_query() -> None:
    vector = load_store()
    retriever = vector.as_retriever(search_kwargs={"k": 2})

    print("\n[检索测试] 问：峨眉山有哪些景点？")
    docs = retriever.invoke("峨眉山有哪些景点？")
    for i, doc in enumerate(docs, 1):
        print(f"  {i}. {doc.page_content[:60].strip()}...")

    retriever_tool = create_retriever_tool(
        retriever,
        name="travel_knowledge_base",
        description="当你搜索旅游相关的知识的时候你就可以调用该工具查询旅游知识库",
    )

    llm = ChatOllama(
        model="qwen3.5:9b",
        base_url=OLLAMA_BASE,
        temperature=0,
        reasoning=False,
    )
    agent = create_agent(tools=[retriever_tool], model=llm)

    print("\n[Agent 测试] 问：峨眉山金顶有什么看点？海拔多少？")
    result = agent.invoke({"messages": [("user", "峨眉山金顶有什么看点？海拔多少？")]})
    print("\n=== Agent 回答 ===")
    print(result["messages"][-1].content)


def main() -> None:
    if "--query" not in sys.argv:
        cleaned = load_and_clean()
        chunks = split_docs(cleaned)
        build_store(chunks)
    run_query()


if __name__ == "__main__":
    main()
