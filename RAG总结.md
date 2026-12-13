# RAG 内容总结

## 1.背景补充

**RAG（Retrieval-Augmented Generation，检索增强生成）**：Facebook AI Research 于 2020 年提出，把传统信息检索系统和生成式大模型结合起来——先从外部知识库检索相关信息，再作为提示交给大模型生成答案。

**解决 LLM 的三个问题**：
- 知识截止：模型只懂训练数据里有的东西，回答会过时
- 幻觉：模型会自信地编错
- 数据安全：敏感信息有泄露风险

RAG 通过检索外部知识库缓解幻觉和时效性问题；相比传统知识库问答（KBQA），它还能处理非结构化文本。

**三个环节**：
- 检索：从知识库里找和问题相关的片段
- 增强：把检索结果和问题拼成更丰富的上下文
- 生成：大模型基于上下文生成回答

**类比**：开卷考试——先翻书，再答题。

**完整流程**：
1. 数据准备与知识库构建：收集数据 → 清洗 → 分块 → embedding 向量化 → 存入向量数据库（FAISS、Milvus 等）
2. 检索模块：问题向量化 → 相似度检索（余弦相似度等）→ 排序取最相关片段
3. 生成模块：上下文融合 → 大模型生成回答

**RAG 的常见问题**：切片简单粗暴、检索不精准、没有大局观。

## 2.RAG 全链路

一条完整链路：

```
文档 → 加载 → 清洗 → 分块 → 向量化 → 存入向量库
                                          ↓
用户问题 → 向量化 → 相似度检索 → 检索结果 + 问题 → 大模型 → 回答
```

### 2.1 文档加载

```python
from langchain_community.document_loaders import UnstructuredWordDocumentLoader

loader = UnstructuredWordDocumentLoader(filepath, mode="elements")
documents = loader.load()   # list[Document]
```

- `mode` 三种粒度：
  - `single`：整个文档一个 Document（文档短时用）
  - `elements`：按段落/标题/列表等元素切（保留语义边界）
  - `paged`：按页切（PDF 类文档常用）
- `elements` 模式的每个 Document 带 `metadata["category"]`（Title / NarrativeText / ListItem / Table / Header / Footer / PageNumber）
- **过滤**：`Header`、`Footer`、`PageNumber` 这些不是正文，要滤掉：

```python
SKIP_CATEGORIES = {"Header", "Footer", "PageNumber"}
filtered = [doc for doc in documents if doc.metadata.get("category") not in SKIP_CATEGORIES]
```

PDF 用 `PyPDFLoader`（需要 `pymupdf`），Word 用 `UnstructuredWordDocumentLoader`（需要 `unstructured`）。

### 2.2 清洗

PDF 提取出来的文本会有排版折行（一句话被换行切断）、页眉页脚混入、乱符号。清洗分两层：

- **正则合并折行**：汉字之间的 `\n` 去掉；标点后的换行去掉；多个空行压成一个
- **jionlp 一键清洗**：

```python
import jionlp as jio
text = jio.clean_text(text)      # HTML、URL、邮箱、电话、异常字符
jio.remove_phone_number(text)    # 只删电话
jio.split_sentence(text)         # 中文分句（做 chunk 有用）
```

注意：不同文档要清洗的东西不同，**没有标准范式**，按文档类型调整。

### 2.3 分块（Chunking）

为什么要分块：embedding 模型和上下文窗口都有长度限制；整篇文档塞进去既不精确也塞不下。

分块参数：

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],   # 优先按段落切，再按句子，最后按字符
    chunk_size=500,        # 每块最大长度
    chunk_overlap=75,      # 块间重叠 ≈ chunk_size 的 10%~15%
    length_function=len,
)
chunks = text_splitter.split_documents(cleaned_documents)
```

- `chunk_size`：按文档内容和 embedding 模型的承受到调
- `chunk_overlap`：防止一句话被切成两半导致语义断裂（前后块共享 75 字）
- `separators`：切分优先级，能按句号/问号切就不按空格切

### 2.4 向量化（Embedding）

把每块文本变成向量（一串数字），语义相近的文本向量距离近。

用本地 Ollama 的 embedding 模型：

```python
from langchain_ollama import OllamaEmbeddings
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", base_url="http://...:11434")
embeddings.embed_documents([texts[0].page_content])   # list[list[float]]
```

### 2.5 向量库（Milvus）

存向量 + 原文 + metadata，支持相似度检索。用 Milvus 存储：

```python
from langchain_milvus import Milvus

vector = Milvus.from_documents(
    documents=split_docs,
    embedding=embeddings,
    connection_args={"uri": "http://192.168.2.197:19530"},
    collection_name="travel_knowledge_base",
    enable_dynamic_field=True,
)
```

- `pymilvus`：Milvus 的 Python 官方 SDK（`MilvusClient(uri=...).get_server_version()` 直接连库用）
- `langchain_milvus`：LangChain 封装，`from_documents` 一步完成"向量化 + 建 collection + 写入"
- `collection_name`：相当于表名，检索时同名加载
- `enable_dynamic_field=True`：允许存 metadata 里的任意字段

**部署与管理**：

- 单机部署：`standalone.bat start`（start / stop / restart / delete），会起 `milvus-standalone` 容器，映射 19530（服务端口）、9091（健康检查）、2379（etcd）
- Python SDK：`pip install pymilvus`，`MilvusClient(uri="http://...:19530").get_server_version()` 可以直连确认服务可用
- 可视化管理用 Attu（Milvus 的网页控制台），一条命令部署：

```bat
docker run -d --name attu -p 3000:3000 -e MILVUS_URL=host.docker.internal:19530 zilliz/attu:v2.5
```

  部署后访问 `http://127.0.0.1:3000`。`host.docker.internal:19530` 是容器内访问宿主机的写法——Attu 跑在容器里、Milvus 在宿主机上，得用这个域名才能连上（19530 是 Milvus 的默认端口）。

**混合检索**：Milvus 3.x 支持 dense（向量语义）+ sparse（BM25 关键词）双字段：

```python
from langchain_milvus import Milvus, BM25BuiltInFunction

vectorstore = Milvus.from_documents(
    documents=chunks,
    embedding=embeddings,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),  # 中文分词
    vector_field=["dense", "sparse"],
    connection_args={"uri": "..."},
    collection_name="car_info",
)
```

### 2.6 检索

三种方式对比：

| 方式 | 原理 | 长处 | 短处 |
| --- | --- | --- | --- |
| 向量检索（Milvus） | embedding 后算相似度 | 语义相近就能召回（问"门票多少钱"能召回"票价"） | 专有名词、型号、数字不敏感 |
| BM25 关键词 | 词频统计（jieba 分词） | 精确命中关键词、数字 | 换个说法就搜不到 |
| 混合检索 | dense + sparse 一起 | 两者互补 | 配置稍复杂 |

BM25 检索：

```python
from langchain_community.retrievers import BM25Retriever
import jieba

def chinese_tokenizer(text):
    return [word for word in jieba.cut(text) if word.strip()]

bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=chinese_tokenizer)
bm25_retriever.invoke("汽车车顶行李架最大载荷是多少？")
```

向量库转检索器：

```python
vector = Milvus(embedding_function=embeddings, connection_args={...}, collection_name="travel_knowledge_base")
retriever = vector.as_retriever(search_kwargs={"k": 2})   # 每次返回最相关的 2 块
```

**检索效果怎么衡量**：

![精确率与召回率](images/precision_recall.png)

### 2.7 接进 create_agent

检索器包装成工具，交给 create_agent：

```python
from langchain_core.tools.retriever import create_retriever_tool
from langchain.agents import create_agent

retriever_tool = create_retriever_tool(
    retriever,
    name="travel_knowledge_base",
    description="当你搜索旅游相关的知识的时候你就可以调用该工具查询旅游知识库",
)

agent = create_agent(tools=[retriever_tool], model=llm)
res = agent.invoke({"messages": [("user", "峨眉山有哪些景点？")]})
```

模型自己决定"这个问题要不要查知识库"：需要就调 `travel_knowledge_base` 工具，拿到检索结果再组织回答。
