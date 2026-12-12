import json
from project.models.ollama_llm import create_ollama_chat
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from state import SLMGenState
from datasets import load_from_disk
import random
# --------------------------------------------------------
# Preprocessing Planner (DATA-AWARE)
# --------------------------------------------------------

preprocess_llm = create_ollama_chat(temp=0.3)


PREPROCESS_PLANNER_PROMPT = PromptTemplate(
    input_variables=[
        "task",
        "dataset_name",
        "sample_data",
        "kd_strategy"
    ],
    template="""
You are an expert NLP preprocessing planner for knowledge distillation.

Task: {task}
Dataset: {dataset_name}
KD Strategy: {kd_strategy}

Here are sample data points from the dataset:

{sample_data}

Your job:
Analyze the samples and decide preprocessing steps required for training a student model.

Rules:

1. Identify text issues:
   - noise (html, urls, symbols)
   - casing
   - multilingual content
2. Decide sequence handling:
   - padding
   - truncation
3. Decide if label alignment is required
4. Keep steps minimal but sufficient

Return JSON ONLY:

{{
  
  "cleaning_steps": [
    "lowercase",
    "remove_urls",
    "normalize_unicode"
  ],

  "sequence_processing": {{
    "padding": true,
    "truncation": true,
    "max_length": number
  }},

  "label_processing": {{
    "required": true/false,
    "type": "classification | seq2seq | none"
  }},
}}

Do not explain.
Return JSON only.
"""
)


def preprocessing_planner_agent(state: SLMGenState):

    # Take small sample from dataset
    dataset = load_from_disk("data/my_dataset_raw")

    try:
        indices = random.sample(range(len(dataset["train"])), 3)
        samples = [dataset["train"][i] for i in indices]

        sample_data = [dict(samples[i]) for i in range(len(samples))]
    except:
        # fallback if dataset is not HF dataset
        sample_data = dataset[:3]

    chain = (
        PREPROCESS_PLANNER_PROMPT
        | preprocess_llm
        | StrOutputParser()
    )

    response = chain.invoke({
        "task": state["task"],
        "dataset_name": state["dataset_name"],
        "sample_data": json.dumps(sample_data, indent=2),
        "kd_strategy": state["distillation_plan"]["kd_strategy"]
    })

    try:
        plan = json.loads(response)
    except:
        raise ValueError("Preprocessing planner returned invalid JSON")

    print("\n🧹 Preprocessing Plan")
    print(json.dumps(plan, indent=2))

    return {
        **state,
        "preprocessing_plan": plan,
    }