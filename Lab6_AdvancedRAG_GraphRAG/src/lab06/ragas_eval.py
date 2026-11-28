"""Optional judge-based faithfulness evaluation using Ragas; adds LLM calls."""
import asyncio


async def score_faithfulness(rows, provider_name, model, ollama_url=None,
                             vertex_project=None, vertex_location=None):
    """Score rows with the selected evaluator; use only after the local comparison.

    This optional path uses Ragas' metric-collection API. Keep the evaluator fixed across
    compared retrieval modes. Scores are judge outputs, not ground-truth labels.
    """
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    if provider_name == "ollama":
        from openai import OpenAI
        client = OpenAI(api_key="ollama", base_url=ollama_url.rstrip("/") + "/v1")
        evaluator = llm_factory(model, provider="openai", client=client)
    else:
        import os
        import litellm
        os.environ["VERTEXAI_PROJECT"] = vertex_project
        os.environ["VERTEXAI_LOCATION"] = vertex_location
        evaluator = llm_factory(
            f"vertex_ai/{model}", provider="litellm", client=litellm.completion
        )

    metric = Faithfulness(llm=evaluator)
    scored = []
    for row in rows:
        result = await metric.ascore(
            user_input=row["question"],
            response=row["answer"],
            retrieved_contexts=[hit["text"] for hit in row["sources"]],
        )
        scored.append({"question": row["question"], "faithfulness": result.value})
    return scored


def score(rows, *args, **kwargs):
    return asyncio.run(score_faithfulness(rows, *args, **kwargs))
