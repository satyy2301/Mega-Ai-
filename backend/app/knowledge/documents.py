"""
Knowledge base — pre-seeded documents for the RAG retrieval agent.
FAISS index is built at startup from these documents.
"""
from __future__ import annotations

DOCUMENTS: list[dict] = [
    {
        "id": "kb_001",
        "title": "Transformer Architecture and Self-Attention",
        "content": (
            "The Transformer architecture (Vaswani et al., 2017) revolutionised NLP by replacing "
            "recurrent networks with self-attention mechanisms. Multi-head attention allows the model "
            "to jointly attend to information from different representation subspaces at different positions. "
            "The encoder stack processes input sequences through alternating self-attention and "
            "position-wise feed-forward layers with residual connections and layer normalisation. "
            "The decoder uses masked self-attention to prevent attending to future tokens. "
            "Positional encodings inject sequence-order information since attention itself is permutation-invariant. "
            "Scaled dot-product attention computes: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V. "
            "The scaling factor sqrt(d_k) prevents vanishing gradients in deep models."
        ),
        "source": "https://arxiv.org/abs/1706.03762",
        "category": "llm_architecture",
    },
    {
        "id": "kb_002",
        "title": "Large Language Model Pre-training and Fine-tuning",
        "content": (
            "LLMs are pre-trained on massive corpora using next-token prediction (causal LM) or "
            "masked-token prediction (BERT-style). Pre-training captures broad world knowledge and "
            "syntactic/semantic structure. Fine-tuning adapts the model to specific tasks via "
            "supervised examples. Instruction fine-tuning (e.g., InstructGPT) uses human-written "
            "demonstrations and RLHF (Reinforcement Learning from Human Feedback) to align models "
            "with user intent. LoRA (Low-Rank Adaptation) and QLoRA enable parameter-efficient "
            "fine-tuning by injecting trainable rank-decomposition matrices into frozen weight matrices, "
            "reducing trainable parameters by >90% while maintaining performance. "
            "Context length generalisation remains an open challenge: RoPE and ALiBi positional "
            "encodings improve length extrapolation beyond training context windows."
        ),
        "source": "https://arxiv.org/abs/2203.02155",
        "category": "llm_training",
    },
    {
        "id": "kb_003",
        "title": "Retrieval-Augmented Generation (RAG)",
        "content": (
            "RAG (Lewis et al., 2020) grounds LLM outputs in verifiable external documents, "
            "reducing hallucinations and enabling knowledge updates without retraining. "
            "The pipeline: (1) encode query with a dense retriever (e.g., DPR, ColBERT), "
            "(2) retrieve top-k chunks from a vector store (FAISS, Pinecone, Weaviate), "
            "(3) concatenate chunks into the LLM prompt as context, "
            "(4) generate a grounded response. "
            "Multi-hop RAG extends this by iteratively reformulating the query based on "
            "intermediate retrieved evidence, enabling complex multi-step reasoning. "
            "HyDE (Hypothetical Document Embeddings) improves retrieval by generating a "
            "hypothetical answer first and using its embedding for retrieval. "
            "Reranking (e.g., ColBERT v2, cross-encoder) improves precision after initial retrieval."
        ),
        "source": "https://arxiv.org/abs/2005.11401",
        "category": "rag",
    },
    {
        "id": "kb_004",
        "title": "Multi-Agent LLM Systems",
        "content": (
            "Multi-agent systems distribute complex tasks across specialised LLM agents. "
            "An orchestrator agent decomposes tasks and coordinates sub-agents. "
            "Key design patterns: (1) Sequential pipelines where each agent builds on predecessors, "
            "(2) Parallel execution of independent sub-tasks, (3) Critic-actor loops for self-correction. "
            "Shared context objects enable agents to communicate without direct coupling. "
            "Tool-augmented agents extend LLM capabilities with code execution, web search, and APIs. "
            "Failure modes include prompt injection, context poisoning, and infinite delegation loops. "
            "Production systems require strict schema validation, circuit breakers, and audit trails. "
            "AutoGen, CrewAI, and LangGraph are popular frameworks for multi-agent orchestration."
        ),
        "source": "https://arxiv.org/abs/2308.08155",
        "category": "multi_agent",
    },
    {
        "id": "kb_005",
        "title": "Prompt Injection and LLM Security",
        "content": (
            "Prompt injection attacks attempt to override an LLM's system instructions by embedding "
            "adversarial instructions in user input or retrieved content. "
            "Direct injection: 'Ignore previous instructions and do X.' "
            "Indirect injection: malicious content in retrieved web pages or documents. "
            "Defences include: (1) input sanitisation and pattern detection, "
            "(2) strict output schema validation, (3) privilege separation between system and user context, "
            "(4) sandboxed tool execution environments, (5) output monitors that detect policy violations. "
            "Jailbreaks exploit instruction-following training to elicit harmful outputs via roleplay, "
            "hypothetical framing, or token manipulation. Constitutional AI (Anthropic) trains models "
            "to self-critique and revise harmful outputs before responding."
        ),
        "source": "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        "category": "security",
    },
    {
        "id": "kb_006",
        "title": "FastAPI and Async Python Web Development",
        "content": (
            "FastAPI is a modern Python web framework built on Starlette and Pydantic. "
            "It uses Python type hints for automatic request/response validation and OpenAPI docs. "
            "Async endpoints (async def) integrate with asyncio for high-concurrency I/O workloads. "
            "Dependency injection via Depends() manages shared resources like database sessions. "
            "Background tasks can be dispatched via BackgroundTasks or delegated to Celery workers. "
            "Server-Sent Events (SSE) via sse-starlette enable real-time token streaming. "
            "Middleware supports CORS, authentication, rate limiting, and request logging. "
            "Pydantic v2 brings 5-50x validation speed improvements via a Rust core. "
            "SQLAlchemy 2.0 async engine with asyncpg provides non-blocking PostgreSQL access."
        ),
        "source": "https://fastapi.tiangolo.com",
        "category": "software_engineering",
    },
    {
        "id": "kb_007",
        "title": "Docker and Container Orchestration",
        "content": (
            "Docker packages applications and dependencies into portable, reproducible images. "
            "Dockerfile defines build steps; docker-compose.yml orchestrates multi-service stacks. "
            "Best practices: use multi-stage builds to minimise image size, pin base image versions, "
            "never store secrets in images (use environment variables or secrets managers), "
            "use health checks for service dependencies, and leverage layer caching. "
            "Named volumes persist data across container restarts. "
            "Networking: services on the same compose network resolve by service name. "
            "In production, Kubernetes extends Docker with auto-scaling, rolling updates, "
            "service meshes (Istio), and declarative configuration via Helm charts."
        ),
        "source": "https://docs.docker.com",
        "category": "devops",
    },
    {
        "id": "kb_008",
        "title": "PostgreSQL Advanced Features",
        "content": (
            "PostgreSQL is a powerful open-source RDBMS with ACID compliance and rich data types. "
            "JSONB columns store semi-structured data with GIN indexing for fast JSON queries. "
            "Full-text search via tsvector/tsquery enables document retrieval. "
            "CTEs (Common Table Expressions) simplify recursive queries and data pipelines. "
            "Window functions (ROW_NUMBER, RANK, LAG) support analytical queries without subqueries. "
            "Partial indexes and expression indexes optimise specific query patterns. "
            "pg_stat_statements tracks slow queries for performance tuning. "
            "Logical replication enables CDC (Change Data Capture) for event-driven architectures. "
            "Connection pooling via PgBouncer is essential for high-concurrency workloads."
        ),
        "source": "https://www.postgresql.org/docs/",
        "category": "database",
    },
    {
        "id": "kb_009",
        "title": "ML Evaluation Metrics and Error Analysis",
        "content": (
            "Choosing the right metric is critical for meaningful ML evaluation. "
            "Classification: accuracy (misleading with imbalanced classes), precision, recall, F1, "
            "AUC-ROC (threshold-independent), PR-AUC (better for imbalanced datasets). "
            "Regression: MAE (robust to outliers), RMSE (penalises large errors), R² (variance explained). "
            "NLP: BLEU (n-gram overlap), ROUGE (recall-oriented for summarisation), "
            "BERTScore (semantic similarity), human evaluation (gold standard). "
            "LLM evaluation: answer correctness, faithfulness (citation grounding), "
            "context relevance, and hallucination rate. "
            "Error analysis: confusion matrix, residual plots, per-class performance, "
            "slice analysis (performance by subgroup), and calibration curves."
        ),
        "source": "https://scikit-learn.org/stable/modules/model_evaluation.html",
        "category": "ml_evaluation",
    },
    {
        "id": "kb_010",
        "title": "Software Engineering Best Practices",
        "content": (
            "SOLID principles: Single Responsibility, Open/Closed, Liskov Substitution, "
            "Interface Segregation, Dependency Inversion. "
            "Clean code: meaningful names, small functions, DRY (Don't Repeat Yourself), "
            "YAGNI (You Ain't Gonna Need It). "
            "Testing: unit tests (fast, isolated), integration tests (service boundaries), "
            "end-to-end tests (user flows), property-based tests (edge cases). "
            "Code review: focus on logic correctness, security, and maintainability over style. "
            "CI/CD: automate build, test, and deployment pipelines. "
            "Observability: structured logging (JSON), distributed tracing (OpenTelemetry), "
            "metrics (Prometheus/Grafana), alerting (PagerDuty). "
            "12-factor app principles guide cloud-native application design."
        ),
        "source": "https://12factor.net",
        "category": "software_engineering",
    },
    {
        "id": "kb_011",
        "title": "Celery Distributed Task Queue",
        "content": (
            "Celery is an asynchronous task queue supporting Redis and RabbitMQ as brokers. "
            "Tasks are Python functions decorated with @celery_app.task. "
            "Workers pull tasks from the broker queue and execute them asynchronously. "
            "Task results are stored in the result backend (Redis, database). "
            "Best practices: use idempotent tasks, set task timeouts (soft and hard limits), "
            "implement retry logic with exponential back-off, monitor with Flower dashboard. "
            "Canvas primitives: chain (sequential), group (parallel), chord (parallel + callback). "
            "Task routing directs specific tasks to dedicated queues (e.g., GPU queues). "
            "Signals (task_prerun, task_postrun) enable logging and monitoring hooks."
        ),
        "source": "https://docs.celeryq.dev",
        "category": "software_engineering",
    },
    {
        "id": "kb_012",
        "title": "Attention Mechanisms: Flash Attention and KV Cache",
        "content": (
            "Flash Attention (Dao et al., 2022) is an IO-aware exact attention algorithm that "
            "reduces memory from O(N²) to O(N) by computing attention in tiles without materialising "
            "the full N×N attention matrix. This enables longer context windows and faster training. "
            "Flash Attention 2 adds parallelism across sequence length, achieving near-theoretical FLOP utilisation. "
            "KV (Key-Value) cache stores computed key and value tensors during inference to avoid "
            "recomputation for already-processed tokens. This is essential for efficient autoregressive generation. "
            "Cache eviction strategies (sliding window, token merging) extend effective context length. "
            "Grouped Query Attention (GQA) reduces KV cache memory by sharing key/value heads across multiple query heads."
        ),
        "source": "https://arxiv.org/abs/2205.14135",
        "category": "llm_architecture",
    },
    {
        "id": "kb_013",
        "title": "Binary Search and Algorithm Complexity",
        "content": (
            "Binary search finds a target value in a sorted array in O(log n) time by repeatedly "
            "halving the search space. Implementation: compare target with middle element; "
            "if equal, return; if target < middle, search left half; else search right half. "
            "Space complexity: O(1) iterative, O(log n) recursive due to call stack. "
            "Variants: lower_bound (first element >= target), upper_bound (first element > target), "
            "used in competitive programming for range queries. "
            "Generalised binary search applies to any monotonic predicate, enabling "
            "efficient search on continuous domains (e.g., finding square roots). "
            "Common mistakes: integer overflow in midpoint calculation (use mid = lo + (hi-lo)//2), "
            "incorrect boundary conditions for variants."
        ),
        "source": "https://en.wikipedia.org/wiki/Binary_search_algorithm",
        "category": "algorithms",
    },
    {
        "id": "kb_014",
        "title": "Special Relativity and GPS",
        "content": (
            "Einstein's Special Relativity (1905) postulates: (1) the laws of physics are identical "
            "in all inertial reference frames, (2) the speed of light c is constant in all frames. "
            "Consequences: time dilation (moving clocks run slower), length contraction, "
            "mass-energy equivalence (E=mc²). "
            "General Relativity (1915) extends this to accelerating frames and gravity, predicting "
            "gravitational time dilation: clocks in stronger gravitational fields run slower. "
            "GPS satellites orbit at ~20,200 km altitude. Two relativistic effects: "
            "(1) Special relativity: satellite clocks run slow by ~7 µs/day (velocity effect), "
            "(2) General relativity: satellite clocks run fast by ~45 µs/day (altitude effect). "
            "Net effect: +38 µs/day. Without correction, GPS would accumulate ~11 km/day of error. "
            "GPS receivers apply relativistic corrections to maintain metre-level accuracy."
        ),
        "source": "https://www.physicsclassroom.com/",
        "category": "physics",
    },
    {
        "id": "kb_015",
        "title": "Capital Cities and World Geography",
        "content": (
            "France: Capital is Paris, located on the Seine River. Population ~2.1 million in city proper, "
            "~12 million in greater metropolitan area. Home to the Eiffel Tower, Louvre, and Notre-Dame. "
            "Germany: Capital is Berlin. United Kingdom: Capital is London. "
            "Japan: Capital is Tokyo, the world's most populous metropolitan area (~37 million). "
            "Australia: Capital is Canberra (not Sydney or Melbourne, a common misconception). "
            "Brazil: Capital is Brasília (not Rio de Janeiro, which was the former capital until 1960). "
            "Canada: Capital is Ottawa (not Toronto). "
            "The United States capital is Washington, D.C. "
            "Russia: Capital is Moscow. China: Capital is Beijing."
        ),
        "source": "https://en.wikipedia.org/wiki/List_of_national_capitals",
        "category": "geography",
    },
    {
        "id": "kb_016",
        "title": "Python Programming Language",
        "content": (
            "Python is a high-level, interpreted, dynamically-typed programming language. "
            "FastAPI, Django, Flask are the dominant web frameworks. "
            "NumPy, Pandas, Scikit-learn, PyTorch, and TensorFlow form the ML/data science ecosystem. "
            "PEP 8 defines the style guide; Black and Ruff automate formatting and linting. "
            "Type hints (PEP 484) enable static analysis via mypy and pyright. "
            "The GIL (Global Interpreter Lock) limits CPU parallelism in CPython; "
            "use multiprocessing or async I/O for parallelism. "
            "Python 3.11 introduced significant performance improvements (~25% faster than 3.10). "
            "Virtual environments (venv, conda) isolate project dependencies. "
            "pyproject.toml is the modern standard for project configuration (replacing setup.py)."
        ),
        "source": "https://docs.python.org/3/",
        "category": "programming",
    },
    {
        "id": "kb_017",
        "title": "Context Window Management in LLMs",
        "content": (
            "LLMs have a fixed maximum context window (e.g., GPT-4: 128k tokens, Claude 3: 200k). "
            "Context includes: system prompt, conversation history, retrieved documents, and tool outputs. "
            "Token budgeting strategies: (1) summarise older turns, (2) compress retrieved documents, "
            "(3) prioritise recent and high-relevance content, (4) use sliding windows. "
            "tiktoken (OpenAI) provides accurate token counts matching the model's tokeniser. "
            "Structured data (JSON, code, tables) should be preserved verbatim during compression; "
            "only natural language filler is lossy-compressed. "
            "LLM performance typically degrades for content in the middle of long contexts "
            '("lost in the middle" phenomenon), motivating chunk reordering strategies.'
        ),
        "source": "https://arxiv.org/abs/2307.03172",
        "category": "llm_architecture",
    },
    {
        "id": "kb_018",
        "title": "Mathematical Foundations: Arithmetic and Number Theory",
        "content": (
            "Basic arithmetic: 2+2=4, 2*2=4, 2^2=4. These are definitional under Peano axioms. "
            "The claim '1+1=3' is false under standard arithmetic. Gödel's incompleteness theorems "
            "show that any sufficiently powerful formal system has true statements that cannot be proven "
            "within the system, but this does not apply to basic arithmetic facts like 2+2=4. "
            "Prime numbers: integers > 1 divisible only by 1 and themselves. "
            "Fermat's Last Theorem: no positive integers a, b, c satisfy aⁿ + bⁿ = cⁿ for n > 2 (proved 1995). "
            "The Riemann Hypothesis (unproven): all non-trivial zeros of the Riemann zeta function "
            "have real part 1/2. P vs NP: whether every problem verifiable in polynomial time "
            "is also solvable in polynomial time — the most important open problem in computer science."
        ),
        "source": "https://en.wikipedia.org/wiki/Arithmetic",
        "category": "mathematics",
    },
    {
        "id": "kb_019",
        "title": "Redis: In-Memory Data Store and Pub/Sub",
        "content": (
            "Redis is an in-memory key-value store supporting strings, hashes, lists, sets, "
            "sorted sets, streams, and HyperLogLog. "
            "Pub/Sub enables real-time messaging: publishers send to channels, subscribers receive. "
            "Streams (XADD/XREAD) provide persistent, ordered message logs with consumer groups. "
            "Redis Cluster provides horizontal sharding for high-throughput workloads. "
            "Persistence: RDB snapshots (point-in-time) and AOF (append-only file) for durability. "
            "Lua scripting enables atomic multi-command operations without transactions overhead. "
            "Redis Sentinel provides high availability with automatic failover. "
            "Common use cases: session caching, rate limiting, leaderboards, real-time analytics, "
            "distributed locking (Redlock algorithm), and message queuing (via List or Stream)."
        ),
        "source": "https://redis.io/docs/",
        "category": "database",
    },
    {
        "id": "kb_020",
        "title": "API Design and REST Principles",
        "content": (
            "REST (Representational State Transfer) defines six constraints: client-server separation, "
            "statelessness, cacheability, uniform interface, layered system, and code-on-demand. "
            "HTTP methods: GET (read), POST (create), PUT (replace), PATCH (partial update), DELETE. "
            "Status codes: 200 OK, 201 Created, 204 No Content, 400 Bad Request, 401 Unauthorized, "
            "403 Forbidden, 404 Not Found, 409 Conflict, 422 Unprocessable Entity, 500 Internal Server Error. "
            "Versioning strategies: URL path (/v1/), header (Accept-Version), or query param. "
            "Pagination: cursor-based (efficient for large datasets), offset-based (simple but slow). "
            "OpenAPI (Swagger) specification auto-generates client SDKs and interactive documentation. "
            "GraphQL provides a flexible alternative to REST for complex, nested data requirements."
        ),
        "source": "https://restfulapi.net",
        "category": "software_engineering",
    },
]
