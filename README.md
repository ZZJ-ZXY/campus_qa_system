# 校园智答

基于 FAQ 与 RAG 的高校事务智能问答系统。

> 当前仓库默认使用“启明学院”虚构演示数据，仅用于课程设计和项目展示，不代表任何真实学校制度。

## 功能

- FAQ 优先回答，未达到可信阈值后自动进入 RAG。
- MySQL 保存完整 FAQ 和多轮会话历史。
- Redis 缓存完整 FAQ 与 jieba 分词结果。
- BM25 在 Python 内存中构建 FAQ 索引。
- 支持教务、奖助、就业、宿舍、校园卡、校园服务六类业务过滤。
- 支持 TXT、Markdown、PDF、DOCX 文档加载。
- 文档采用父子分块：子块检索，父块提供完整上下文。
- BGE-M3 生成稠密向量和稀疏向量。
- Milvus 执行稠密与稀疏混合检索。
- BGE-Reranker 对父块候选重新排序。
- 本地 BERT 判断通用咨询和校园专业咨询。
- 大模型选择直接检索、查询扩写、子查询拆分、查询简化四种策略。
- FastAPI + WebSocket 提供流式回答。
- MySQL 保存最近会话，支持会话列表、切换和刷新恢复。
- 固定问候语拦截，直接返回自我介绍或寒暄结果。
- RAG 服务懒加载，FAQ 和问候语无需等待重型模型启动。

## 回答流程

```text
用户问题
  ↓
问候语规则拦截
  ↓
FAQ BM25 检索
  ├─ 可信命中 → 返回FAQ答案
  └─ 未命中
       ↓
     BERT意图识别
     ├─ 通用问题 → 大模型直接回答
     └─ 校园专业咨询
          ↓
        四策略选择与问题改写
          ↓
        BGE-M3查询向量
          ↓
        Milvus混合检索
          ↓
        子块转父块并按parent_id去重
          ↓
        BGE-Reranker重排序
          ↓
        构建参考资料Prompt
          ↓
        大模型流式回答
```

## 技术栈

```text
Python / FastAPI / WebSocket
MySQL / Redis
BM25 / jieba
BERT / Transformers / PyTorch
BGE-M3 / BGE-Reranker
Milvus / PyMilvus
LangChain / OpenAI兼容接口
HTML / CSS / JavaScript
```

## 目录

```text
campus_qa_system/
├─ app.py                      FastAPI与WebSocket接口
├─ qa_system.py                问候语、FAQ、RAG统一路由
├─ config.ini                  本地配置，不提交真实密钥
├─ config.example.ini          配置模板
├─ faq/
│  ├─ bm25_search.py           FAQ检索
│  ├─ mysql_client.py          MySQL访问
│  ├─ redis_client.py          Redis缓存
│  └─ conversation_store.py    会话历史
├─ rag/
│  ├─ document_loader.py       文档加载
│  ├─ document_splitter.py     父子切块
│  ├─ embedding_service.py     BGE-M3
│  ├─ milvus_client.py         Milvus连接和入库
│  ├─ milvus_search.py         混合检索
│  ├─ rerank_service.py        BGE-Reranker
│  ├─ query_classifier.py      BERT意图识别
│  ├─ strategy_selector.py     四策略选择
│  ├─ context_builder.py       上下文组装
│  ├─ prompt_builder.py        Prompt模板
│  └─ rag_service.py           RAG总流程
├─ static/index.html           前端页面
├─ scripts/                    数据同步、采集与模型训练脚本
├─ tests/                      单元测试、集成测试与验收脚本
├─ docs/                       数据来源、测试矩阵与简历材料
└─ sql/campus_qa_init.sql      数据库初始化
```

## 本地依赖服务

启动项目前需要运行：

```text
MySQL     localhost:3306
Redis     localhost:6379 / DB1
Milvus    http://localhost:19530
```

本地模型目录：

```text
D:\APP\Model\bert_campus_intent
D:\APP\Model\bge-m3
D:\APP\Model\bge-reranker-large
```

## 安装

```powershell
cd D:\MyProjects\campus_qa_system
python -m pip install -r requirements.txt
```

把 `config.example.ini` 复制为 `config.ini`，填写本地MySQL密码。

API Key不要写进配置文件：

```powershell
$env:DEEPSEEK_API_KEY="真实密钥"
$env:DEEPSEEK_BASE_URL="https://api.deepseek.com"
```

## 初始化

1. 执行数据库脚本：

```text
sql/campus_qa_init.sql
```

2. 写入演示FAQ：

```powershell
python scripts\seed_demo_faq.py
```

3. 生成虚构演示文档：

```powershell
python scripts\generate_demo_dataset.py
```

4. 将文档写入Milvus：

```powershell
python scripts\ingest_documents.py
```

5. 启动服务：

```powershell
python app.py
```

浏览器访问：

```text
http://127.0.0.1:8080
```

## 意图模型

重新生成训练数据：

```powershell
python scripts\generate_intent_dataset.py
```

微调模型：

```powershell
python scripts\train_campus_intent.py
```

当前验证集指标：

```text
Accuracy      98.81%
Precision     98.98%
Recall        98.61%
Macro F1      98.78%
```

指标仅对应当前演示数据集，不代表真实校园生产数据表现。

## 主要测试

```text
tests/test_greetings.py
tests/test_query_classifier.py
tests/test_campus_intent_model.py
tests/test_strategy_selector.py
tests/test_rag_service.py
tests/test_integrated_qa.py
tests/test_websocket_stream.py
tests/test_conversation_memory.py
tests/test_full_matrix.py
```

## 稳定标题设计

- 左侧历史列表按 `session_id` 分组，一个会话只显示一条。
- 标题固定使用该会话的第一个问题。
- 后续问答只增加轮数。
- 回答流式完成后只更新左侧会话列表，不重绘整个聊天区域。

## 数据说明

- `rag/demo_data/` 为虚构演示数据。
- `rag/data/` 保存从河北工程技术学院官网采集的公开资料，默认不提交GitHub。
- 官方新闻稿和评奖结果不作为政策依据。
- 正式使用前必须替换为学校最新官方资料并重新评估。

## 已知边界

- 扫描版PDF尚未接入OCR。
- FAQ阈值和Milvus权重仍需使用真实测试集调优。
- 当前意图模型基于半自动生成的演示语料，需要人工扩充真实问法。
- 当前项目未实现API鉴权和限流。
- 前端只恢复当前会话，不做账号级权限隔离。
