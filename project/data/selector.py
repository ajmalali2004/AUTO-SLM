from huggingface_hub import list_datasets
from itertools import islice
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from state import SLMGenState
from project.data.data_registry import AVAILABLE_DATASETS
from project.models.ollama_llm import create_ollama_chat
 
dataset_selector_llm = create_ollama_chat()


DATASET_SELECTOR_PROMPT = PromptTemplate(
    input_variables=["task","user_quary", "dataset_options"],
    template="""
You are an NLP dataset selector.

Task: {task}

user task:{user_quary}

Available datasets:
{dataset_options}

Output ONLY dataset name.
"""
)


# ============================================================
# 🧠 DATASET SELECTOR AGENT (Registry + HF Fallback)
# ============================================================

def dataset_selector_agent(state: SLMGenState):
    task = state["task"]
    user_quary = state["user_quary"]
     
    # ========================================================
    # 1️⃣ If Task Exists in Registry
    # ========================================================
    if task in AVAILABLE_DATASETS:

        dataset_names = [
            d["name"] for d in AVAILABLE_DATASETS[task]
        ]

        dataset_options = "\n".join(dataset_names)

        chain = (
            DATASET_SELECTOR_PROMPT
            | dataset_selector_llm
            | StrOutputParser()
        )

        dataset_name = chain.invoke({
            "task": task,
            "user_quary": user_quary,
            "dataset_options": dataset_options
        }).strip()

        print(f"✅ Selected from registry: {dataset_name}")
        return {**state, "dataset_name": dataset_name}


    # ========================================================
    # 2️⃣ If Not in Registry → Search Hugging Face Hub
    # ========================================================
    print("⚠️ Task not in registry. Searching Hugging Face Hub...")

    datasets = list(islice(list_datasets(search=task), 50))

    # Filter private/gated
    datasets = [
        d for d in datasets
        if not d.private and not d.gated
    ]

    # Rank by likes
    ranked = sorted(
        datasets,
        key=lambda x: x.likes if x.likes else 0,
        reverse=True
    )

    if not ranked:
        raise ValueError("No datasets found on Hugging Face Hub.")

    # Take top 5 candidates
    top_candidates = ranked[:5]
    dataset_options = "\n".join([d.id for d in top_candidates])

    chain = (
        DATASET_SELECTOR_PROMPT
        | dataset_selector_llm
        | StrOutputParser()
    )

    dataset_name = chain.invoke({
        "task": task,
        "dataset_options": dataset_options,
        "user_quary": user_quary
    }).strip()

    print(f"🌍 Selected from HuggingFace Hub: {dataset_name}")

    return {**state, "dataset_name": dataset_name}