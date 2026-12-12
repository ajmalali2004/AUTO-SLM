# ============================================================
# 📊 EVALUATION PLANNER AGENT
# Maps task type → correct metric + evaluation mode
# ============================================================

import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from state import SLMGenState


_eval_llm = ChatOllama(model="gpt-oss:120b-cloud", temperature=0)

_EVAL_PROMPT = PromptTemplate(
    input_variables=["task"],
    template="""
You are an NLP evaluation planner.

Task: {task}

Select the correct evaluation metric using these rules:
- summarization      → rouge
- translation        → bleu
- text_classification → accuracy
- nli                → accuracy
- paraphrase         → accuracy
- question_answering → squad
- instruction_tuning → rouge

Return JSON only — no explanation:

{{
  "metric" : "rouge | bleu | accuracy | squad",
  "mode"   : "text_generation | classification | qa"
}}
""",
)

# Hard-coded fallback map so the pipeline works even without Ollama
_FALLBACK_MAP = {
    "summarization":       {"metric": "rouge",    "mode": "text_generation"},
    "translation":         {"metric": "bleu",     "mode": "text_generation"},
    "text_classification": {"metric": "accuracy", "mode": "classification"},
    "nli":                 {"metric": "accuracy", "mode": "classification"},
    "paraphrase":          {"metric": "accuracy", "mode": "classification"},
    "question_answering":  {"metric": "squad",    "mode": "qa"},
    "instruction_tuning":  {"metric": "rouge",    "mode": "text_generation"},
}


def evaluation_planner_agent(state: SLMGenState) -> SLMGenState:

    task = state["task"]

    try:
        chain = _EVAL_PROMPT | _eval_llm | StrOutputParser()
        response = chain.invoke({"task": task}).strip()
        response = response.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        plan = json.loads(response)

    except Exception as e:
        print(f"⚠️  Eval planner LLM failed ({e}), using fallback map.")
        plan = _FALLBACK_MAP.get(task, {"metric": "rouge", "mode": "text_generation"})

    print("\n📊 Evaluation Plan")
    print(f"   metric : {plan['metric']}")
    print(f"   mode   : {plan['mode']}")

    return {**state, "evaluation_plan": plan}