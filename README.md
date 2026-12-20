# Token-Cost-Optimizer
A lightweight, XGBoost-powered LLM query router that classifies incoming prompts by difficulty to balance response quality and token cost.



# Token-Cost-Optimizer

A lightweight, XGBoost-powered LLM query router that classifies incoming prompts by difficulty to balance response quality and token cost.

## Highlights

- **~20% lower latency** compared to routing every request to the larger model
- **~37% lower token cost** via difficulty-based routing
- **~3% overall performance trade-off** across evaluated quality metrics

## Architecture

```mermaid
flowchart LR
    A[Incoming Request] --> B["Transformer Encoder (all-MiniLM-L6-v2)<br/>dim: 384"]
    B --> C{XGBoost Classifier}
    C -->|Complex| D[openai/gpt-oss-120b]
    C -->|Simple| E[openai/gpt-oss-20b]
    D --> F[Final Result]
    E --> F
```

## Performance Comparison

| Metric       | LLM (`gpt-oss-120b`) | SLM (`gpt-oss-20b`) | Better Direction |
| :----------- | :------------------: | :-----------------: | :--------------: |
| Completeness |        0.626         |        0.500        |      Higher      |
| Faithfulness |        0.652         |        0.710        |      Higher      |
| Relevance    |        0.966         |        0.964        |      Higher      |
| Latency      |        0.849         |        0.675        |      Lower       |

## Tech Stack & Versions

- **Runtime:** Python `>=3.12`
- **API & Validation:** FastAPI, Uvicorn, Pydantic
- **Embeddings & Routing:** Sentence Transformers (`384`-dim `all-MiniLM-L6-v2` encoder), XGBoost
- **Experiment Tracking & Packaging:** MLflow, `uv`
- **Containers & GitOps:** Docker, Kubernetes (`Deployment`, `Service`, `Secret`), Argo CD, GitHub Actions

> **Exact versions:** Check `uv.lock` or `pyproject.toml` for locked dependency versions in your environment.
