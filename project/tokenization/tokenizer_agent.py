
from state import SLMGenState
from transformers import AutoTokenizer
from datasets import load_from_disk


# ============================================================
# 🔧 NESTED FIELD HANDLER
# ============================================================

def get_nested(example, field):
    keys = field.split(".")
    value = example
    for k in keys:
        value = value[k]
    return value

# ============================================================
# 🔧 SCHEMA ADAPTER (CORE LOGIC)
# ============================================================

def apply_schema(example, input_fields, target_field):

    # Handle multiple input fields
    input_parts = []
    for field in input_fields:
        try:
            value = get_nested(example, field)
            input_parts.append(f"{field}: {value}")
        except Exception as e:
            input_parts.append(f"{field}: [MISSING]")

    input_text = "\n".join(input_parts)

    try:
        target_text = str(get_nested(example, target_field))
    except:
        target_text = ""

    return {
        "input_text": input_text,
        "target_text": target_text
    }


# ============================================================
# 🔤 TOKENIZER AGENT (FIXED)
# ============================================================

def Tokenizer_agent(state: SLMGenState):

    dataset = load_from_disk("data/my_dataset_cleaned")

    plan = state["distillation_plan"]
    student_model = state["student_model"]

    kd_strategy = plan["kd_strategy"]
    tokenization = plan["tokenization"]
    max_input_length = plan["max_input_length"]
    max_output_length = plan["max_output_length"]

    # 🔥 FIX: get schema correctly
    schema = state["auto_schema"]
    input_fields = schema["input_fields"]
    target_field = schema["target_field"]

    print("\n🔤 Tokenizer Agent")
    print("KD Strategy:", kd_strategy)
    print("📌 Schema:", schema)

    # --------------------------------------------------------
    # 🔧 LOAD TOKENIZER
    # --------------------------------------------------------
    if 'student' or 'shared' in tokenization:
        tokenizer = AutoTokenizer.from_pretrained(student_model)
    else:
        raise ValueError("Only student tokenizer supported currently")

    # --------------------------------------------------------
    # 🔁 APPLY SCHEMA ADAPTER (CRITICAL STEP)
    # --------------------------------------------------------
    dataset = dataset.map(
        lambda x: apply_schema(x, input_fields, target_field)
    )

    # Debug
    print("🧪 Sample after schema mapping:")
    print(dataset["train"][0])

    # --------------------------------------------------------
    # 🔤 TOKENIZATION
    # --------------------------------------------------------
    if kd_strategy in ["logit_kd", "hybrid_kd", "sequence_kd"]:

        def tokenize(example):

            model_inputs = tokenizer(
                example["input_text"],
                max_length=max_input_length,
                truncation=True,
                padding="max_length"
            )

            labels = tokenizer(
                example["target_text"],
                max_length=max_output_length,
                truncation=True,
                padding="max_length"
            )
            labels_ids = labels["input_ids"]

            labels_ids = [
            token if token != tokenizer.pad_token_id else -100
            for token in labels_ids
            ]

            # Append new fields (DO NOT REMOVE OLD ONES)
            example["input_ids"] = model_inputs["input_ids"]
            example["attention_mask"] = model_inputs["attention_mask"]
            example["labels"] = labels_ids

            return example

    else:
        raise ValueError(f"Unsupported KD strategy: {kd_strategy}")

    # --------------------------------------------------------
    # 🔁 APPLY TOKENIZATION
    # --------------------------------------------------------
    tokenized_dataset = dataset.map(tokenize)

    tokenized_dataset.save_to_disk("data/my_dataset_tokenized")

    print("✅ Tokenization complete")

    return {
        **state,
        "tokenized_dataset": tokenized_dataset,
        "student_tokenizer": tokenizer
    }