# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-08-10

### Added
- **Master Production Release**: EIKAP v1.0.0 is officially released.
- **Platform Architecture**: Plugin-based architecture with `EIKAPModule` base class.
- **Module Catalog**: 14 core modules powering 15 distinct business use cases spanning Classical Stats, ML, DL, CV, NLP, and RAG.
- **Universal Module Contract**: Strict 9-point contract enforcement for all modules ensuring Metadata, Schemas, Explainability, Human-Review Framing, Latency, Grounding, Calibration, Maturity, and MLflow compatibility.
- **API Platform**: FastAPI backend with JWT authentication, generic execution endpoints, and Server-Sent Events (SSE) RAG streaming.
- **Maturity Enforcement**: Standard, Beta, and Restricted maturity levels, with API header propagation and restricted audit logging (`restricted_audit.jsonl`).
- **User Dashboard**: Streamlit-based business portal with KPI Analytics, RAG Assistant (with citations), Intelligent Search, Restricted Review Console, and ML Insights.
- **Admin Console**: Streamlit-based operations portal with Module Health, System Logs, Access Control, Restricted Audit, and Configuration tabs.
- **End-to-End Testing**: Comprehensive test suite verifying all modules, the contract validator, and API endpoints.
- **Docker Production Assets**: Multi-stage Dockerfiles (`Dockerfile.api`, `Dockerfile.frontend`) and `docker-compose.yml` for unified, production-ready deployments.
- **CLI Utilities**: Built-in CLI for administrative management (`eikap-admin`).
- **Documentation**: Extensive `README.md` covering architecture, use cases, API, and deployment.

### Completed
- Successfully completed all 15 roadmap phases leading to the production release.
