from datasets import load_dataset
from project.data.data_registry import AVAILABLE_DATASETS
from state import SLMGenState


# ============================================================
# 📦 DATASET LOADER AGENT
# ============================================================

def dataset_loader_agent(state: SLMGenState):

    task = state["task"]
    dataset_name = state["dataset_name"]

    print(f"📦 Loading dataset: {dataset_name}")

    # ========================================================
    # 1️⃣ Check if dataset exists in registry
    # ========================================================
    if task in AVAILABLE_DATASETS:

        for dataset in AVAILABLE_DATASETS[task]:
            if dataset["name"] == dataset_name:

                hf_id = dataset["hf_id"]
                config = dataset.get("config")

                dataset_obj = load_dataset(
                    hf_id,
                    config
                )

                # ⭐ LIMIT DATASET SIZE
                if "train" in dataset_obj:
                    dataset_obj["train"] = dataset_obj["train"].select(range(20))

                if "validation" in dataset_obj:
                    dataset_obj["validation"] = dataset_obj["validation"].select(range(5))

                if "test" in dataset_obj:
                    dataset_obj["test"] = dataset_obj["test"].select(range(5))

                print("✅ Loaded from registry configuration")
                print("📊 Dataset limited to 1000 train samples")
                
                dataset_obj.save_to_disk("data/my_dataset_raw")

                return {
                    **state,
                    "dataset": dataset_obj,
                    "dataset_config": dataset
                }

    # ========================================================
    # 2️⃣ Fallback: Load directly from Hugging Face Hub
    # ========================================================
    print("🌍 Loading directly from Hugging Face Hub...")

    dataset_obj = load_dataset(dataset_name)

    # ⭐ LIMIT DATASET SIZE
    if "train" in dataset_obj:
        dataset_obj["train"] = dataset_obj["train"].select(range(20))

    if "validation" in dataset_obj:
        dataset_obj["validation"] = dataset_obj["validation"].select(range(5))

    if "test" in dataset_obj:
        dataset_obj["test"] = dataset_obj["test"].select(range(5))

    print("📊 Dataset limited to 1000 train samples")
    
    dataset_obj.save_to_disk("data/my_dataset_raw")

    return {
        **state,
        "dataset": dataset_obj,
        "dataset_config": None
    }
