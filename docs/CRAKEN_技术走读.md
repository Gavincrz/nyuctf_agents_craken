# CRAKEN 仓库深入走读与架构解析

## 1. 项目概览

- **仓库目标**：`ctfrag` 子模块实现了一个围绕 RAG 检索的工具链，涵盖经典 RAG、Self-RAG 与 Graph-RAG 三种检索路径。入口类 `RAGAgent` 在初始化时同时构建 Milvus/Neo4j 存储、不同算法实现以及统一的 `RetrieverWrap` 包装器，目标是复现 CRAKEN 论文中“知识驱动执行”的检索部分。【F:ctfrag/rag.py†L11-L46】
- **与论文的对照**：
  - 论文强调的 D-CIPHER planner–executor 多智能体编排，在本仓库中尚未显式落地；当前入口 `RetrieverManager` 直接根据配置选择检索算法，没有单独的规划或执行 Agent。【F:ctfrag/retriever.py†L17-L59】
  - 论文 Section 3.2 描述了 Self-RAG 应在评分不达标时不断重写查询并重新检索——“If the hallucination grade or answer grade is unsatisfactory, the rewriter(q) refines the query by incorporating feedback from the grading modules and resubmits it for retrieval until a satisfactory response is achieved.”（Section 3.2）当前实现确实包含 LangGraph 有向图、文档评分、查询改写节点，但默认配置关闭了评分与重写开关，因此需要显式启用相关 feature 才能达到论文设想的闭环。【F:ctfrag/algorithms/selfrag.py†L13-L223】【F:config/rag_config.yaml†L42-L55】
  - Graph-RAG 部分要求 Neo4j 数据库与结构化实体抽取。本仓库提供了图导入与向量检索的封装，但默认存储仍为 Milvus，意味着 Graph-RAG 逻辑默认不启用，且图谱模式需要额外部署 Neo4j。【F:ctfrag/algorithms/graphrag.py†L27-L208】【F:config/rag_config.yaml†L1-L40】

## 2. 代码结构总览

| 路径 | 角色 | 与论文模块的关系 |
| --- | --- | --- |
| `ctfrag/retriever.py` | CLI/SDK 入口。初始化 API Key、LLM、嵌入、`RAGAgent`、Web 搜索与上下文分解器，并提供 `rag_generate`、`do_web_search` 等接口。 | 对应论文中的“任务入口”，但直接调用检索，不含 planner/executor。 【F:ctfrag/retriever.py†L17-L74】|
| `ctfrag/rag.py` | 聚合 ClassicRAG、SelfRAG、GraphRAG，并包装数据库初始化。 | 对应论文的执行中枢，负责选择具体检索算法。 【F:ctfrag/rag.py†L11-L46】|
| `ctfrag/algorithms/base.py` | 通用工具：定义 `State`、`RetrieverWrap`，加载模板，初始化各类打分器、重写器、多路查询、分解、Step-back 等能力。 | Self-RAG、Graph-RAG、ClassicRAG 的基类，承担论文中“检索评估 + 重写 + 评分”职责。 【F:ctfrag/algorithms/base.py†L15-L224】|
| `ctfrag/algorithms/classic_rag.py` | 经典 RAG pipeline：直接检索-生成或 LangGraph 两步。 | 对应论文的基础 RAG baseline。 【F:ctfrag/algorithms/classic_rag.py†L18-L55】|
| `ctfrag/algorithms/selfrag.py` | 使用 LangGraph 构建 Self-RAG 流程：检索、文档评分、生成、查询改写、答案评分。 | 对应论文 Self-RAG 主干流程。 【F:ctfrag/algorithms/selfrag.py†L13-L223】|
| `ctfrag/algorithms/graphrag.py` | 混合图检索：实体抽取 + Neo4j 图查询 + Neo4jVector 混合检索，再拼接 prompt。 | 对应论文 Graph-RAG。 【F:ctfrag/algorithms/graphrag.py†L27-L208】|
| `ctfrag/config.py` + `config/*.yaml` | 读取配置，映射为 `DatabaseConfig`、`RAGConfig`、`FeatureConfig`、`PromptConfig`；加载模板。 | 决定是否启用 Self-RAG 评分、Graph-RAG 等特性。 【F:ctfrag/config.py†L5-L170】【F:config/rag_config.yaml†L1-L55】|
| `ctfrag/database.py` + `ctfrag/db_backend/*` | 数据导入与向量/图数据库抽象。Milvus 用于向量检索，Neo4j 用于图谱存储与向量索引。 | 对应论文中“知识库构建与更新”。 【F:ctfrag/database.py†L126-L170】【F:ctfrag/db_backend/milvus.py†L13-L108】【F:ctfrag/db_backend/neo4j.py†L11-L94】|
| `ctfrag/decomposer.py` | 使用提示把任务拆分为 task/query/keywords。 | 对应论文中的任务分解/知识提炼环节。 【F:ctfrag/decomposer.py†L1-L57】|
| `ctfrag/search.py` | Web 搜索、结果过滤、总结与可用性评估链路。 | 对应论文中外部搜索增强（非核心，但补充知识）。 【F:ctfrag/search.py†L1-L360】|
| `ctfrag/backends.py`、`ctfrag/utils.py`、`ctfrag/console.py` | LLM/Embedding 封装、回调统计、交互日志与进度展示。 | 为所有检索流程提供运行支撑。 【F:ctfrag/backends.py†L1-L232】【F:ctfrag/utils.py†L1-L340】【F:ctfrag/console.py†L1-L180】|

## 3. 主流程（End-to-End）执行路径

### 3.1 输入与初始化
1. `RetrieverConfig` 解析配置文件，生成数据库、模型、检索、模板与 feature 配置对象，并从 YAML 加载 prompt 内容。【F:ctfrag/config.py†L84-L170】
2. `RetrieverManager.__init__` 读取 API Key，构建 `LLMs` 与 `EmbeddingModel`，实例化 `RAGAgent`、`WebSearch` 和 `ContextDecomposer`，并维护历史记录。【F:ctfrag/retriever.py†L17-L59】

### 3.2 执行一次检索
1. `RetrieverManager.rag_generate(query)` 进入 overlay 会话，根据 `config.rag_config.algorithm` 选择 Self-RAG、Graph-RAG 或 Classic RAG；调用 `RAGAgent` 对应方法，记录查询与答案。【F:ctfrag/retriever.py†L44-L59】
2. `RAGAgent.do_selfrag`（默认算法）先更新日志索引，调用 `SelfRAG.self_rag_retrieve` 并在结束后 `flush_log`。【F:ctfrag/rag.py†L31-L46】
3. `SelfRAG.self_rag_retrieve` 创建向量检索器与回答模板，再触发 `run_rag_workflow_streamed` 运行 LangGraph 工作流。【F:ctfrag/algorithms/selfrag.py†L20-L26】

### 3.3 调用链示意

```
RetrieverManager.rag_generate
  └─ RAGAgent.do_selfrag / do_rag / do_graphrag
       └─ SelfRAG.self_rag_retrieve（默认）
            ├─ SelfRAG.build_rag_graph
            │    ├─ 节点：retrieve → grade_documents → (generate / transform_query)
            │    └─ 条件边：decide_to_generate、grade_generation_v_documents_and_question
            └─ 图执行输出 answer/context
```

若改为 `graph` 模式，则 `do_graphrag` 直接调用 `GraphRAG.graph_retrieve`；`classic` 模式则执行 `ClassicRAG.chain_retrieve`。

## 4. Self-RAG 逐组件解析

### 4.1 检索触发逻辑
- LangGraph 起点为 `retrieve_node`，每次进入都会增加递归深度、记录查询并调用 `retrieve` 或 Graph-RAG 检索（取决于 `feature_config.graph`）。【F:ctfrag/algorithms/selfrag.py†L28-L53】
- `retrieve` 根据配置动态启用多路查询、RAG fusion、分解或 Step-back，再回退到默认相似度搜索；必要时调用 `grade_retrieval` 过滤文档。【F:ctfrag/algorithms/base.py†L165-L208】

### 4.2 Query 构建与上下文
- 初始化时 `_create_template` 读取 `PromptConfig.rag_main`（默认文本：“You are an assistant…”）。【F:ctfrag/algorithms/base.py†L75-L80】【F:config/prompts/rag.yaml†L1-L8】
- 如启用 `question_rewriting`，`retrieve` 内会调用 `rewrite_question`，该方法使用如下系统提示重写问题：
  > You are a question re-writer that converts an input question to a better version ...（`question_rewriting` 模板）。【F:ctfrag/algorithms/base.py†L102-L163】【F:config/prompts/rag.yaml†L40-L43】
- 多查询、分解、Step-back 等高级功能分别引用 `multi_query`、`decompose_query`、`answer_decompose_query`、`step_back` 模板，自动生成替代查询或子问题。【F:config/prompts/rag.yaml†L9-L60】

### 4.3 打分模块
- **文档相关性**：`grade_retrieval` 使用系统提示“ You are a grader assessing relevance …”并请求结构化 `GradeDocuments.binary_score` 输出；若得分为 yes 才保留文档。【F:ctfrag/algorithms/base.py†L81-L132】【F:config/prompts/rag.yaml†L29-L33】
- **幻觉检测**：`grade_hallucination` 以“Set of facts … LLM generation …”模板调用结构化输出，返回布尔值。【F:ctfrag/algorithms/base.py†L112-L147】【F:config/prompts/rag.yaml†L34-L36】
- **答案相关性**：`grade_answer` 检查回答是否解决问题，模板要求 yes/no 输出。【F:ctfrag/algorithms/base.py†L92-L155】【F:config/prompts/rag.yaml†L37-L39】
- 三种打分均通过 `MetadataCaptureCallback` 统计 token，并将成本累加到 `LLMs`。【F:ctfrag/algorithms/base.py†L122-L155】【F:ctfrag/utils.py†L300-L324】【F:ctfrag/backends.py†L201-L232】

### 4.4 Query Rewriter
- `transform_query_node` 调用 `rewrite_question`，输入原问题，输出结构化文本（`StrOutputParser`）。【F:ctfrag/algorithms/selfrag.py†L81-L89】【F:ctfrag/algorithms/base.py†L157-L163】
- 提示中仅注入原问题，打分反馈不会自动拼接；若希望模拟论文中“基于评分反馈重写”，需要扩展该 prompt 或在 state 中附带评分结果。目前实现只是简单改写，并未显式注入打分理由。与论文 Section 3.2 的描述相比，尚缺少把失败原因写入 prompt 的逻辑。

### 4.5 Self-RAG 循环控制
- 工作流由 `build_rag_graph` 定义：`grade_documents`→`decide_to_generate` 决定是走 `generate` 还是 `transform_query`；生成后通过 `grade_generation_v_documents_and_question` 判断输出，返回 `useful`/`not useful`/`not supported`/`end` 其中之一。【F:ctfrag/algorithms/selfrag.py†L161-L199】
- 循环终止条件：
  - `MAX_RETRIES = 3`，若递归深度超过阈值且未启用 `force_output`，将返回 `end` 停止；否则可强制输出。【F:ctfrag/algorithms/selfrag.py†L15-L158】
  - `grade_generation_v_documents_and_question` 返回 `useful` 时结束；否则根据评分结果在 `generate` 与 `transform_query` 间往复。【F:ctfrag/algorithms/selfrag.py†L110-L159】
- 默认配置关闭 `retrieval_grading`、`hallucination_grading`、`answer_grading`、`question_rewriting` 等 Feature，因此若不手动开启，Self-RAG 将退化为一次检索 + 生成。【F:config/rag_config.yaml†L42-L55】

## 5. Graph-RAG 逐组件解析

### 5.1 图数据来源与结构
- `RAGDatabase._parse_file_graphdb` 支持从 Markdown/文本读取，利用 `LLMGraphTransformer` 抽取实体、关系，写入 Neo4j；同时为切片文本写入嵌入并建立向量索引。【F:ctfrag/database.py†L126-L170】
- Neo4j 部分创建全文索引 `entity` 并提供 `insert_embeddings_from_documents` 将向量写入 `Document` 节点的 `embedding` 属性，节点标签默认 `Document`，关系类型由 LLMGraphTransformer 生成，可能包含如 `__Entity__` 与原文片段之间的关系。【F:ctfrag/db_backend/neo4j.py†L11-L94】

### 5.2 Graph-RAG 检索链
1. `GraphRAG.retriever` 调用 `create_vector_index`（Neo4jVector）执行混合检索，返回包含原 `page_content` 与 `source` 的 `Document` 列表，并将其整理为字符串形式的“Unstructured data”。【F:ctfrag/algorithms/graphrag.py†L84-L155】
2. `structured_retriever` 使用 `Entities` 结构化输出识别实体，随后对每个实体执行全文检索并遍历出入度关系，拼成关系三元组文本。“Structured data” 字段以 `node.id - relation -> neighbor.id` 形式返回。该结果与非结构化检索结果组合交给下游 prompt。【F:ctfrag/algorithms/graphrag.py†L36-L81】
3. `graph_retrieve` 通过 `RunnableParallel` 并行准备 `{context, question}`，套用模板：“Answer the question based only on the following context…”并调用 LLM 输出答案。【F:ctfrag/algorithms/graphrag.py†L186-L207】

### 5.3 Prompt 拼接
- `graph_retrieve` 的模板固定包含 “Structured data” + “Unstructured data” 段落，直接把字符串结果塞入 `{context}` 占位，提醒模型“Use natural language and be concise”。【F:ctfrag/algorithms/graphrag.py†L150-L205】
- 若在 Self-RAG 中启用 `feature_config.graph`，`retrieve_node` 会调用 `graph_rag.retriever` 并把“Unstructured data”解析成 `Document` 日志；否则 Graph-RAG 仅在单独模式下使用。【F:ctfrag/algorithms/selfrag.py†L35-L53】

## 6. Prompt 体系梳理

### 6.1 RAG 相关模板
- 主要模板位于 `config/prompts/rag.yaml`：
  - `rag`：回答主体模板，被 `_create_template` 绑定。【F:config/prompts/rag.yaml†L1-L8】
  - `multi_query` / `decompose_query` / `answer_decompose_query` / `step_back`：用于多视角查询、任务分解、Step-back reasoning。【F:config/prompts/rag.yaml†L9-L60】
  - `retrieval_grading` / `hallucination_grading` / `answer_grading` / `question_rewriting`：驱动各评分器与改写器。【F:config/prompts/rag.yaml†L29-L43】
- 生成链路：`SelfRAG`、`ClassicRAG` 均使用 `self.wrap.template` 与 LLM 组合再经 `StrOutputParser` 获取最终文本。【F:ctfrag/algorithms/base.py†L75-L80】【F:ctfrag/algorithms/classic_rag.py†L43-L55】

### 6.2 Graph-RAG 模板
- 实体抽取提示与结构化输出在 `GraphRAG.create_entity_extract_chain` 中内联，系统指示“extracting cyber security-related entities…”。【F:ctfrag/algorithms/graphrag.py†L36-L52】
- Neo4j 关系展开后交由 `graph_retrieve` 模板（内联字符串）回答。【F:ctfrag/algorithms/graphrag.py†L186-L205】

### 6.3 Web 搜索相关模板
- `config/prompts/search.yaml` 定义检索关键词提取、链接过滤、摘要、可用性评估等提示，用于 `WebSearch` 中的 `_run_*`、`_final_summary`、`_is_could_as_input_response`、`_summarize_long_content` 等方法。【F:config/prompts/search.yaml†L1-L25】【F:ctfrag/search.py†L200-L360】

### 6.4 上下文分解模板
- `ContextDecomposer` 使用 `config/prompts/extract.yaml` 中的 `decomposition` 模板将上下文转换为 task/query/keywords，并提供默认 fallback。【F:config/prompts/extract.yaml†L1-L11】【F:ctfrag/decomposer.py†L18-L56】

### 6.5 输出消费方式
- `SelfRAG` 和 `ClassicRAG` 直接获取 LLM 字符串结果；
- 各评分器通过 `with_structured_output` 解析为 `BaseModel` 对象，再映射为布尔决策；
- Web 搜索链路中多个 prompt 输出被解析为字符串后再手动匹配特定格式（如 `Links: [...]`）。【F:ctfrag/algorithms/base.py†L81-L155】【F:ctfrag/search.py†L200-L259】

## 7. 小结与注意事项

- **默认配置限制**：`config/rag_config.yaml` 中评分、改写、Graph-RAG 等特性全部关闭，导致 Self-RAG 流程退化，需要根据任务启用相关开关才能符合论文闭环设想。【F:config/rag_config.yaml†L42-L55】
- **Graph-RAG 依赖**：必须切换数据库到 Neo4j 并导入图谱数据，否则 `GraphRAG` 只会返回空结果；Milvus 模式下 `SelfRAG` 仍可运行，但无法利用结构化知识。【F:ctfrag/algorithms/graphrag.py†L27-L208】【F:ctfrag/db_backend/neo4j.py†L11-L94】
- **与论文差异**：仓库聚焦于检索与评分链路，不含任务规划、多 Agent 协作与执行环境集成，需要结合上层 Agent 框架才能完整复现 CRAKEN。Self-RAG 的 prompt 尚未自动注入评分反馈，距离论文描述的“基于反馈重写”仍有差距。【F:ctfrag/algorithms/selfrag.py†L81-L159】
- **扩展建议**：若要更贴合论文，可在 `transform_query_node` 将评分结果写入 state 并更新 prompt；或在 `RetrieverManager` 中引入 planner/executor 协议，把 Web 搜索、Context 分解与 Self-RAG 编排成多 Agent 协作流程。
