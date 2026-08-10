# Changelog

All notable changes to EIKAP will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0] - 2026-08-10

### Added
- Streamlit Enterprise User Dashboard Application (`apps/dashboard/main.py`) featuring 5 business analytics views:
  - Executive Analytics & KPIs (`apps/dashboard/components/analytics_view.py`): Top KPI metrics, Plotly revenue trends, regional breakdown pie chart, category bar chart, executive report generator, and CSV exports
  - RAG Knowledge Assistant (`apps/dashboard/components/rag_view.py`): Conversational chat interface (`st.chat_message`) with inline citation references (`[1]`, `[2]`), source document list, confidence meter, document uploader (`.txt`, `.md`, `.pdf`), and prompt injection warnings
  - Intelligent Document Search (`apps/dashboard/components/search_view.py`): Semantic document search with Top K slider, category filters, and ranked passage cards with relevance progress bars
  - Restricted Modules Review UI (`apps/dashboard/components/restricted_view.py`): Human-in-the-loop review console for high-risk modules (Resume Screening with Fairness Audit results, Financial Analytics, Fraud Detection, Credit Risk) with human decision logging
  - ML & Predictive Insights (`apps/dashboard/components/ml_view.py`): Customer Churn prediction visualizer with SHAP feature importance and Product Recommendation visualizer with SVD matrix weights
- Unit & component test suite for User Dashboard (305 total platform tests passing)



### Added
- Streamlit Admin & Operations Web Application (`apps/admin/main.py`) featuring 5 interactive operations tabs:
  - Platform Health & Readiness Probe (CPU, Memory, Uptime, readiness status)
  - Module Registry & Compliance Matrix Viewer (interactive Universal Module Contract checker)
  - Model Deployment & Versioning Control (latency target gauges, model reloader)
  - Rate Limiting & User Access Manager (JWT sessions, demo_mode toggle, IP rate limits)
  - Restricted Module Audit Log Viewer (filterable audit log table, risk score distribution, human-review compliance stats)
- Structured JSONL Audit Logger (`apps/admin/audit.py`) for tracking high-risk restricted module executions (`logs/restricted_audit.jsonl`)
- Operations Manager (`apps/admin/operations.py`) integrating platform metrics, system checks, and registry reporting
- CLI Admin Utilities (`apps/cli/admin_cli.py`, `apps/cli/main.py`) offering command-line subcommands (`eikap-admin health`, `modules`, `compliance`, `audit`, `user`)
- Unit & compliance test suite for Admin & Operations platform (296 total platform tests passing)



### Added
- Modular FastAPI API Platform serving all registered EIKAP business use case modules (`apps/api/main.py`)
- Authentication router (`/api/v1/auth/login`, `/api/v1/auth/me`) with JWT Bearer token generation & validation
- System health and readiness probes (`/health`, `/ready`)
- Module registry & compliance management endpoints (`/api/v1/modules/`, `/{module_name}`, `/{module_name}/compliance`, `/category/{category}`)
- Unified prediction and batch prediction APIs (`/api/v1/predict/{module_name}`, `/predict/batch/{module_name}`, `/explain`, `/evaluate`)
- Server-Sent Events (SSE) token streaming endpoint (`/api/v1/rag/stream` POST/GET) for RAG chat interfaces with citation delivery and prompt injection defense
- Dedicated restricted module router (`/api/v1/restricted/{module_name}`) with structural human-review framing validation and audit logging
- Custom `EIKAPMiddleware` surfacing process time (`X-Process-Time`) and maturity label (`X-EIKAP-Maturity`) response headers
- Global FastAPI exception handlers mapping `EIKAPBaseError`, `PromptInjectionError`, `GroundingViolationError`, `RateLimitError` to clean JSON errors
- Unit & integration test suite for API platform (283 total platform tests passing)



### Added
- Fairness audit package (`fairness/metrics.py`, `fairness/bias_detector.py`, `fairness/audit_harness.py`) supporting Disparate Impact ratio (80% rule), Demographic Parity Difference, Equalized Odds, and Average Odds metrics
- `ProxyBiasDetector` for scanning text and features for gender, age, and location proxies
- `FairnessAuditHarness` for group pass rate evaluation and structured Markdown audit report generation
- `ResumeScreeningModule` (Restricted maturity) providing NLP skill extraction, score parity, embedded bias audit, and recruiter recommendation framing (strictly NO action/decision output keys)
- `FinancialAnalyticsModule` (Restricted maturity) providing cash flow volatility calculation, corporate liquidity ratio, debt-to-equity risk scoring, revenue anomaly detection, and CFO recommendation framing (strictly NO action/decision output keys)
- Chronological out-of-sample time-series evaluation for Financial Analytics without lookahead bias
- Unit & contract compliance test suite for restricted modules (259 total platform tests passing)



### Added
- RAG Platform module with shared retrieval engine powering three use-case frontends (ADR-003: one retrieval engine, three front-ends)
- Document loaders: `TextFileLoader`, `MarkdownLoader`, `PDFTextLoader` with `DocumentLoaderFactory`
- Text chunking strategies: `FixedSizeChunker`, `SentenceChunker`, `RecursiveChunker` with `ChunkerFactory`
- Embedding generation: `TfidfEmbedder` (scikit-learn TF-IDF) and `DenseEmbedder` (deterministic hash-based) with `EmbedderFactory`
- FAISS-based `FAISSVectorStore` with metadata filtering, batch operations, and persistence (save/load)
- `RetrievalEngine` with citation-traced retrieval pipeline: ingest → chunk → embed → store → query → defend → retrieve → cite
- `PromptInjectionDefender` with 10 regex-based injection pattern detectors (scan, defend, sanitize)
- **Mandatory citation support** for grounding per Universal Module Contract — every retrieved claim traces to a specific source chunk
- Three use-case frontends sharing one retrieval engine:
  - `KnowledgeAssistant` — conversational Q&A with inline citation references
  - `DocumentSearcher` — ranked passage search with relevance scoring
  - `MultiDocQA` — cross-document answer synthesis with source attribution
- `RAGEvaluationHarness` with 5 built-in evaluation cases (factual retrieval, multi-source synthesis, keyword search, grounding test, negative test)
- `RAGModule` integration with `EIKAPModule` interface (Standard maturity)
- Pydantic v2 schemas: `RAGInput`, `RAGOutput`, `RAGCitation`
- Unit & compliance test suite for RAG module (231 total platform tests passing)



### Added
- Recommendation Engine module with `CollaborativeRecommender` (TruncatedSVD matrix factorization, User-based/Item-based CF)
- `ContentBasedRecommender` (TF-IDF metadata similarity embeddings & user profile feature aggregation)
- `HybridRecommender` (Standard maturity — weighted CF + CB score fusion, cold-start popularity fallback mitigation)
- `RecommendationEvaluator` (Precision@K, Recall@K, MAP@K, NDCG@K ranking evaluation metrics)
- `RecommendationModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for recommendation module (148 total platform tests passing)

## [0.8.0] - 2026-08-07

### Added
- Computer Vision & Image Analytics module with `ImagePreprocessor` (resizing, grayscale, ImageNet normalization, Gaussian blur, Otsu thresholding)
- `VisionFeatureExtractor` using pre-trained Torchvision backbones (ResNet18 / MobileNetV3), color histograms, and Canny edge detection
- `ProductDefectInspector` (Standard maturity — manufacturing scratch, structural anomaly, discoloration detection with bounding box localization)
- `DocumentOCRParser` (Standard maturity — binarization, contour text region detection, receipt parsing extracting merchant, date, total, line items)
- `ComputerVisionModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for computer vision module (138 total platform tests passing)

## [0.7.0] - 2026-08-07

### Added
- Natural Language Processing & Text Analytics module with `TextPreprocessor` and `TextEmbedder` (TF-IDF & dense embeddings)
- `TopicModeler` implementing Scikit-Learn LDA & NMF topic extraction
- `SentimentAnalyzer` (Standard maturity — VADER/lexicon hybrid sentiment and aspect-based sentiment)
- `ResumeScreener` (Restricted maturity — skill matching, job scoring, fairness audit check for gender/age/location proxies, recruiter-framed recommendations)
- `SupportTicketClassifier` (Standard maturity — category routing, urgency scoring, error/account entity extraction)
- `NLPModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for NLP module (128 total platform tests passing)

## [0.6.0] - 2026-08-07

### Added
- Deep Learning module with `TabularDataset` and `create_data_loaders` for PyTorch tabular pipelines
- PyTorch Neural Network architectures: `TabularMLP`, `TabularResNet`, and `CategoricalEmbeddingNet` (Entity Embeddings)
- `PyTorchTrainer` with `EarlyStopping`, LR scheduling (`ReduceLROnPlateau`), CPU/CUDA auto-device management, and model checkpointing
- `DeepLearningModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for deep learning (115 total platform tests passing)

## [0.5.0] - 2026-08-06

### Added
- Machine Learning module with `BaseMLModel` ABC, joblib model persistence, and MLflow experiment tracking
- `CustomerChurnModel` (Standard maturity — XGBoost/RandomForest churn prediction with top risk factor extraction)
- `FraudDetectionModel` (Restricted maturity — LightGBM/XGBoost fraud detection framed strictly as human-investigator recommendations)
- `CreditRiskModel` (Restricted maturity — Probability-calibrated classifier using `CalibratedClassifierCV` with ECE verification)
- `MLEvaluator` computing classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, ECE) and regression metrics (RMSE, MAE, R2)
- `HyperparameterTuner` supporting GridSearch & RandomSearch cross-validation
- `MachineLearningModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for machine learning (104 total platform tests passing)

## [0.4.0] - 2026-08-06

### Added
- Statistical Analysis module with `HypothesisTester` supporting t-tests, ANOVA, Chi-square, Mann-Whitney U, Kruskal-Wallis, Wilcoxon
- `NormalityTester` with Shapiro-Wilk, D'Agostino-Pearson, KS tests, and parametric vs non-parametric test auto-selection
- `CorrelationAnalyzer` for Pearson, Spearman, Kendall tau, and Partial correlation
- `DistributionFitter` for distribution fitting (norm, expon, lognorm, gamma), AIC/BIC goodness-of-fit, and confidence intervals
- `StatisticalFeatureSelector` for ANOVA F-classif, Chi2, Mutual Info, and VIF multicollinearity scoring
- `StatisticalReportGenerator` generating Markdown statistical summary reports
- `StatisticalAnalysisModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for statistical analysis (89 total platform tests passing)

## [0.3.0] - 2026-08-06

### Added
- Business Analytics module with Matplotlib & Plotly dual-engine chart rendering
- Chart components: `TrendChart`, `DistributionChart`, `CorrelationChart`, `FeatureImportanceChart`, and `ChartExporter` (PNG, SVG, HTML, base64)
- `KPIDashboard` computing SaaS/Enterprise metrics: MRR, ARR, CAC, LTV, LTV:CAC, ARPU, Churn Rate, Conversion Rate, NPS
- `CustomerAnalytics` with RFM segmentation, cohort retention matrix, and CLV distribution
- `SalesAnalytics` with revenue breakdown by region/category, sales rep performance, discount impact, and funnel analysis
- `ExecutiveReportGenerator` producing GitHub-flavored Markdown and standalone styled HTML reports
- Real-time KPI refresh engine: `KPIStreamer` WebSocket publisher and `LiveKPIPublisher`
- `BusinessAnalyticsModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for analytics (69 total platform tests passing)

## [0.2.0] - 2026-08-06

### Added
- Data Pipeline module with `BaseLoader` ABC and `LoaderFactory` (CSV/TSV, Excel, JSON/JSONL, Parquet)
- Data validation framework: `DataValidator` and `SchemaValidator` with schema inference and serialization
- Data cleaning suite: `DuplicateDetector` (exact & fuzzy matching), `MissingValueHandler`, `OutlierDetector` (IQR, Z-score, modified Z-score)
- Data profiling module: `DataProfiler` for numeric, categorical, temporal statistics and correlation matrix
- Feature engineering: `FeatureTransformer` for date, interaction, polynomial, binned, text, and ratio features
- Memory optimization: `MemoryOptimizer` for numeric downcasting and string-to-category conversion
- ETL pipeline orchestrator: `ETLPipeline`, `PipelineStep`, `PipelineResult`, `PipelineBuilder`
- 15 reproducible, realistic synthetic data generators matching all platform use cases
- `DataPipelineModule` integration with `EIKAPModule` interface
- Unit & compliance test suite for data pipeline (51 tests total passing)

## [0.1.0] - 2026-08-06

### Added
- Initial project structure and repository setup
- EIKAPModule plugin interface with maturity labels (standard/restricted)
- Universal Module Contract with 10 automated compliance checks
- Module Compliance Test Suite skeleton
- Shared infrastructure: configuration, logging, exceptions, DI container
- Docker Compose setup with PostgreSQL, Redis, MLflow server
- GitHub Actions CI pipeline with lint, test, and compliance jobs
- Pre-commit hooks (ruff, mypy, trailing whitespace)
- Developer tooling (Makefile, .env.example)
- Initial ADRs for key architecture decisions
