# Enterprise Intelligent Knowledge Analytics Platform (EIKAP)

![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)
![Status](https://img.shields.io/badge/status-Production-success.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**Enterprise Intelligent Knowledge Analytics Platform (EIKAP)** is a comprehensive, production-grade enterprise system designed to unify classical statistics, machine learning, deep learning, computer vision, natural language processing, and retrieval-augmented generation (RAG) into a single, cohesive, and scalable platform.

## Table of Contents

- [Platform Architecture & Core Philosophy](#platform-architecture--core-philosophy)
- [Module Catalog & 15 Business Use Cases](#module-catalog--15-business-use-cases)
- [Universal Module Contract Matrix](#universal-module-contract-matrix)
- [API Platform & RAG Streaming](#api-platform--rag-streaming)
- [Admin & Operations Console](#admin--operations-console)
- [User Dashboard](#user-dashboard)
- [Quickstart & Local Installation](#quickstart--local-installation)
- [Production Docker Deployment](#production-docker-deployment)
- [Component Sitemap](#component-sitemap)

## Platform Architecture & Core Philosophy

EIKAP employs a strict **Plugin-based architecture** centered around the `EIKAPModule` base class. Every analytical, predictive, or generative capability is implemented as an isolated module that guarantees compliance with the overarching system standards.

**Key Concepts:**
- **Standard vs Restricted Maturity Labels**: Modules are explicitly tagged with a maturity level. Standard modules operate autonomously, whereas Restricted modules enforce "human-in-the-loop" review constraints and stringent audit logging.
- **Universal Module Contract Enforcement**: Before any module is integrated or invoked via the API, it must programmatically pass a 9-point contract verification suite, ensuring predictable, interpretable, and safe execution.
- **Microservices-ready Monorepo**: Designed as a modular monolith, the core logic is easily adaptable into microservices, integrated seamlessly with a FastAPI-driven backend and Streamlit frontends.

## Module Catalog & 15 Business Use Cases

EIKAP covers a wide spectrum of enterprise needs across 14 core modules, powering 15 distinct business use cases:

| Domain | Module | Business Use Case | Maturity |
|---|---|---|---|
| **Stats** | Customer Churn | 1. Identify at-risk customers using survival analysis | Standard |
| **Stats** | A/B Testing | 2. Statistical validation of marketing campaigns | Standard |
| **ML** | Sales Forecasting | 3. Time-series prediction of quarterly sales | Standard |
| **ML** | Pricing Optimization | 4. Dynamic price elasticity modeling | Standard |
| **ML** | Fraud Detection | 5. Anomaly detection in financial transactions | Restricted |
| **DL** | Demand Forecasting | 6. Neural network-based supply chain demand prediction | Standard |
| **DL** | Customer LTV | 7. Deep learning estimation of Lifetime Value | Standard |
| **CV** | Quality Inspection | 8. Automated visual defect detection on assembly lines | Standard |
| **CV** | Retail Analytics | 9. Foot traffic and heat mapping via store cameras | Standard |
| **NLP** | Sentiment Analysis | 10. Social media and support ticket sentiment scoring | Standard |
| **NLP** | Contract Analysis | 11. Automated entity and clause extraction from legal documents | Restricted |
| **RAG** | Knowledge Base Assistant | 12. Generative Q&A against internal corporate wikis | Standard |
| **Analytics**| Executive KPI Dashboard | 13. Real-time aggregation of multi-departmental metrics | Standard |
| **Restricted**| Automated Loan Approval | 14. High-risk credit scoring requiring human review | Restricted |
| **Restricted**| HR Resume Screening | 15. Bias-monitored automated candidate shortlisting | Restricted |

## Universal Module Contract Matrix

EIKAP’s cornerstone is the Universal Module Contract, enforced by `src/core/contract_validator.py`. It guarantees 9 non-negotiable checks for every module:

1. **Metadata Definition**: Valid ID, display name, version, and clear description.
2. **Schema Enforcement**: Pydantic input and output schemas must be well-defined.
3. **Explainability**: Outputs must include SHAP, LIME, or heuristic-based explanations.
4. **Human-Review Framing**: Clear framing text indicating if/why human review is required.
5. **Latency Bounds**: Modules must declare expected P95 latency (e.g., <500ms).
6. **Grounding (RAG/NLP)**: Generative outputs must cite context sources.
7. **Calibration**: Probabilistic outputs must include confidence intervals or scores.
8. **Maturity Labeling**: Explicit tagging as `STANDARD`, `BETA`, or `RESTRICTED`.
9. **MLflow Integration**: Modules must be compatible with MLflow for tracking parameters and metrics.

## API Platform & RAG Streaming

The EIKAP backend is powered by FastAPI, offering high-performance, asynchronous endpoints:

- **Authentication**: JWT-based authentication at `/api/v1/auth/login`.
- **Module Execution**: Generic execution endpoint at `/api/v1/modules/{module_id}/execute`.
- **RAG Streaming**: Server-Sent Events (SSE) streaming for generative AI responses via `/api/v1/rag/stream`.
- **Maturity Headers**: API responses include `X-EIKAP-Maturity` and `X-EIKAP-Human-Review-Required` headers to guide frontend behavior.

## Admin & Operations Console

A dedicated Streamlit application (`apps/admin/main.py`) provides operators with a comprehensive control plane:
- **5 Operations Tabs**: Module Health, System Logs, Access Control, Restricted Audit, and Configuration.
- **Restricted Audit Logger**: Immutable JSONL logs tracking executions of Restricted modules (`logs/restricted_audit.jsonl`).
- **CLI Utilities**: Use `python -m src.cli.eikap_admin` for terminal-based management tasks.

## User Dashboard

The business-facing Streamlit application (`apps/dashboard/main.py`) delivers unified intelligence:
- **KPI Analytics**: Visualizing real-time business metrics.
- **RAG Assistant**: Conversational Q&A with real-time streaming and citation grounding.
- **Intelligent Search**: NLP-powered search across enterprise data.
- **Restricted Review Console**: A dedicated queue for human-in-the-loop validation of Restricted module outputs.
- **ML Insights**: Explainability dashboards for predictive models.

## Quickstart & Local Installation

### Prerequisites
- Python 3.11+
- Git

### Setup Steps
1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd enterprise-intelligent-knowledge-analytics-platform-EIKAP--DS-7
   ```
2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
4. **Run Tests:**
   ```bash
   pytest tests/
   ```
5. **Launch the API Server:**
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   ```
6. **Launch Dashboards:**
   ```bash
   # User Dashboard (Port 8501)
   streamlit run apps/dashboard/main.py
   # Admin Console (Port 8502)
   streamlit run apps/admin/main.py --server.port 8502
   ```

## Production Docker Deployment

Deploy the entire EIKAP stack using the provided Docker Compose configuration, featuring multi-stage builds for optimized images.

```bash
# Build and run all services in detached mode
docker-compose up -d --build

# View logs
docker-compose logs -f
```

Services exposed:
- **FastAPI Backend**: `http://localhost:8000`
- **User Dashboard**: `http://localhost:8501`
- **Admin Console**: `http://localhost:8502`

## Component Sitemap

```
EIKAP/
├── apps/                    # Streamlit Frontends
│   ├── admin/main.py        # Admin & Operations Console
│   └── dashboard/main.py    # End-User Dashboard
├── src/                     # Core Backend
│   ├── api/                 # FastAPI Endpoints
│   ├── core/                # EIKAPModule, Contract Validator
│   ├── modules/             # 14 Core Modules (Stats, ML, DL, CV, NLP, RAG)
│   ├── cli/                 # CLI Admin tools
│   └── utils/               # Shared utilities
├── tests/                   # Pytest E2E and Unit Test Suites
├── logs/                    # Audit logs (e.g., restricted_audit.jsonl)
├── docker-compose.yml       # Production orchestration
├── Dockerfile.api           # API multi-stage build
├── Dockerfile.frontend      # Streamlit multi-stage build
└── requirements.txt         # Project dependencies
```
