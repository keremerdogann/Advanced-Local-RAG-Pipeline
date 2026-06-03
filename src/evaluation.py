import os
import json
import numpy as np
from trulens_eval import Feedback, Tru, TruLlama
from trulens_eval.feedback.provider import LiteLLM as fLiteLLM
from trulens.core.metric.metric import Selector

def setup_trulens_evaluator(query_engine, app_id, judge_model="ollama/llama3:8b-instruct-q4_K_M"):
    try:
        provider = fLiteLLM(model_engine=judge_model, api_base=os.getenv("OLLAMA_API_BASE", "http://localhost:11434"))
    except Exception as exc:
        print(f"⚠️ TruLens hakem modeli başlatılamadı: {exc}")
        return None

    def answer_relevance_metric(prompt, response):
        result = provider.relevance_with_cot_reasons(prompt=prompt, response=response)
        score = float(result[0]) if isinstance(result, tuple) else float(result)
        return score, {"reason": "Relevance hesabı"}

    feedbacks = [
        Feedback(answer_relevance_metric, name="Answer Relevance").on_input_output(),
    ]
    
    return TruLlama(query_engine, app_id=app_id, feedbacks=feedbacks)
