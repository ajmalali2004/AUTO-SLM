from project.models.ollama_llm import create_ollama_chat
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from state import SLMGenState
from datasets import load_from_disk
import json
import random

field_detector_llm = create_ollama_chat(temp=0)


# ============================================================
# 🧠 PROMPT
# ============================================================

FIELD_DETECTION_PROMPT = PromptTemplate(
    input_variables=["task", "keys", "samples"],
    template="""
You are an NLP dataset analyzer.

Task: {task}

Dataset keys:
{keys}

Sample examples:
{samples}

Return ONLY JSON:

{{
  "input_fields": ["field1", "field2"],
  "target_field": "field_name"
}}

Rules:
- input_fields can be one or more fields
- For QA → include context + question
- For NLI → include premise + hypothesis
- For translation → include source language field (e.g. translation.en)
- Use dot notation for nested fields
- Do not explain
"""
)


# ============================================================
# ✂️ SAMPLE TRUNCATION (IMPORTANT)
# ============================================================

def truncate_sample(sample, max_len=200):
    return {
        k: str(v)[:max_len]
        for k, v in sample.items()
    }


# ============================================================
# 🧠 AGENT
# ============================================================

def llm_field_detection_agent(state: SLMGenState):

    dataset = load_from_disk("data/my_dataset_raw")
    task = state["task"]

    # --------------------------------------------------------
    # 1️⃣ Take random samples (better than fixed)
    # --------------------------------------------------------
    indices = random.sample(range(len(dataset["train"])), 3)
    samples = [dataset["train"][i] for i in indices]

    # truncate samples (avoid long inputs)
    samples_list = [truncate_sample(dict(s)) for s in samples]

    # correct keys
    keys = list(samples_list[0].keys())

    # --------------------------------------------------------
    # 2️⃣ LLM call
    # --------------------------------------------------------
    chain = FIELD_DETECTION_PROMPT | field_detector_llm | StrOutputParser()

    response = chain.invoke({
        "task": task,
        "keys": keys,
        "samples": samples_list
    })

    try:
        fields = json.loads(response)
        input_fields = fields.get("input_fields", [])
        target_field = fields.get("target_field")

    except:
        print("⚠️ LLM failed, using fallback")
        

    # --------------------------------------------------------
    # 3️⃣ Safety fallback (VERY IMPORTANT)
    # --------------------------------------------------------
    if not input_fields or not target_field:
        print("⚠️ Invalid schema, fallback triggered")
        input_fields = [state.get("detected_input_field")]
        target_field = state.get("detected_target_field")

    schema = {
        "input_fields": input_fields,
        "target_field": target_field
    }

    print("🔍 Final Schema:", schema)

    return {
        **state,
        "auto_schema": schema
    }