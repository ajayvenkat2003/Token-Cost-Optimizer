# Token-Cost-Optimizer
A lightweight, XGBoost-powered LLM query router that classifies incoming prompts by difficulty to balance response quality and token cost.

# Architecture


flowchart LR
    A[Incoming Request] --> B[Transformer Encoder(all-MiniLM-L6-v2)<br/>dim: 384]
    B --> C{XGBoost Classifier}
    C -->|Complex| D[openai/gpt-oss-120b]
    C -->|Simple| E[openai/gpt-oss-20b]
    D --> F[Final Result]
    E --> F


# Performance Comparison

| Metric       | LLM   | SLM (Small Language Model) | 
| :----------: | :---: | :------------------------: |
| Completeness | 0.626 | 0.500                      |
| Faithfulness | 0.652 | 0.710                      |
| Relevance    | 0.966 | 0.964                      |
| Latency      | 0.849 | 0.675                      |

~20% Reduction in Latency
~37% Reduction in cost
~3% overall performance trade-off

## Tech Stack & Versions

- **Python:** `>=3.12` 
- **API & Validation:** FastAPI, Uvicorn, Pydantic 
- **Embeddings & Routing:** Sentence Transformers (`384`-dim encoder; `v6.3.0` on PyPI as of Nov 2026), XGBoost
- **Experiment Tracking & Packaging:** MLflow, `uv`
- **Containers & GitOps:** Docker, Kubernetes (`Deployment`, `Service`, `Secret`), Argo CD,Github Actions

> Tip: Look at the uv.lock or pyproject.toml to get exact versions of packages

