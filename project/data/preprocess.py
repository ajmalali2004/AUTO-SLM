import unicodedata
from state import SLMGenState
from datasets import load_from_disk

# --------------------------------------------------------
# 🧹 CLEANING FUNCTIONS
# --------------------------------------------------------

def normalize_unicode(text):
    return unicodedata.normalize("NFKC", str(text))

def remove_extra_spaces(text):
    return " ".join(text.split())

def remove_html(text):
    import re
    return re.sub(r"<.*?>", "", text)


CLEANING_FUNCTIONS = {
    "normalize_unicode": normalize_unicode,
    "remove_extra_spaces": remove_extra_spaces,
    "remove_html": remove_html
}

'''
# --------------------------------------------------------
# 🧠 CLEANING AGENT (ONLY CLEANING)
# --------------------------------------------------------

def preprocessing_agent(state: SLMGenState):

    dataset = load_from_disk("data/my_dataset")
    plan = state["preprocessing_plan"]
    fields = state["auto_schema"]

    input_field = fields.get("input_fields",[])
    target_field = fields.get("target_field")

    cleaning_steps = plan.get("cleaning_steps", [])

    def clean_text(text):
        for step in cleaning_steps:
            if step in CLEANING_FUNCTIONS:
                text = CLEANING_FUNCTIONS[step](text)
        return text

    def process(example):

        # -------------------------
        # 🧹 CLEAN INPUT
        # -------------------------
        example[input_field] = clean_text(example[input_field])

        # -------------------------
        # 🧹 CLEAN TARGET (if exists)
        # -------------------------
        if target_field and target_field in example:
            example[target_field] = clean_text(example[target_field])

        return example

    # Apply cleaning
    cleaned_dataset = dataset.map(process)
    cleaned_dataset.save_to_disk("data/my_dataset_cleaned")

    print("\n🧹 Data cleaning completed")

    return {
        **state,
        "clean_dataset": cleaned_dataset
    }
    '''

# --------------------------------------------------------
# 🧠 CLEANING AGENT (FIXED)
# --------------------------------------------------------

def preprocessing_agent(state: SLMGenState):

    dataset = load_from_disk("data/my_dataset_raw")
    plan = state["preprocessing_plan"]
    fields = state["auto_schema"]

    input_fields = fields.get("input_fields", [])   # list
    target_field = fields.get("target_field")

    cleaning_steps = plan.get("cleaning_steps", [])

    def clean_text(text):
        if text is None:
            return ""
        for step in cleaning_steps:
            if step in CLEANING_FUNCTIONS:
                text = CLEANING_FUNCTIONS[step](text)
        return text

    def process(example):

        # -------------------------
        # 🧹 CLEAN ALL INPUT FIELDS
        # -------------------------
        for field in input_fields:
            if field in example:
                example[field] = clean_text(example[field])

        # -------------------------
        # 🧹 CLEAN TARGET FIELD
        # -------------------------
        if target_field and target_field in example:
            example[target_field] = clean_text(example[target_field])

        return example

    # Apply cleaning
    cleaned_dataset = dataset.map(process)

    cleaned_dataset.save_to_disk("data/my_dataset_cleaned")

    print("\n🧹 Data cleaning completed")

    return {
        **state,
        "clean_dataset": cleaned_dataset
    }