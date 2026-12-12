def build_prompt(state, example) -> str:

    task_type = state["task"]
    schema = state["auto_schema"]

    # ------------------------------
    # 🧠 EXTRACT INPUT TEXT PROPERLY
    # ------------------------------
    input_fields = schema.get("input_fields", [])

    if len(input_fields) == 1:
        text = example[input_fields[0]]
    else:
        # for multi-input tasks (QA, NLI etc.)
        text = {field: example[field] for field in input_fields}

    # ------------------------------
    # 📝 SUMMARIZATION
    # ------------------------------
    if task_type == "summarization":

        return f"""You are an expert summarization system.

Summarize the following text into a concise and accurate summary.

Rules:
- Capture only key points
- No extra explanation

Text:
{text}

Summary:"""

    # ------------------------------
    # 🌍 TRANSLATION
    # ------------------------------
    elif task_type == "translation":

        src = state.get("source_lang", "en")
        tgt = state.get("target_lang", "ml")

        return f"""Translate the following sentence from {src} to {tgt}.

Sentence:
{text}

Translation:"""

    # ------------------------------
    # ❓ QUESTION ANSWERING
    # ------------------------------
    elif task_type == "question_answering":

        context = example.get("context", "")
        question = example.get("question", "")

        return f"""Read the context and answer the question.

Context:
{context}

Question:
{question}

Answer:"""

    # ------------------------------
    # 🏷️ TEXT CLASSIFICATION
    # ------------------------------
    elif task_type == "text_classification":

        labels = state.get("labels", [])

        return f"""Classify the following text.

Labels:
{labels}

Text:
{text}

Answer:"""

    # ------------------------------
    # 🧠 NLI
    # ------------------------------
    elif task_type == "nli":

        premise = example.get("premise", "")
        hypothesis = example.get("hypothesis", "")

        return f"""Determine the relationship.

Premise:
{premise}

Hypothesis:
{hypothesis}

Answer (entailment/contradiction/neutral):"""

    # ------------------------------
    # 💬 INSTRUCTION TUNING
    # ------------------------------
    elif task_type == "instruction_tuning":

        instruction = example.get("instruction", "")
        context = example.get("context", "")

        return f"""You are a helpful AI assistant.

Instruction:
{instruction}

Context:
{context}

Response:"""

    # ------------------------------
    # 🧾 PARAPHRASE
    # ------------------------------
    elif task_type == "paraphrase":

        q1 = example.get("question1", "")
        q2 = example.get("question2", "")

        return f"""Are these two sentences paraphrases?

Sentence 1:
{q1}

Sentence 2:
{q2}

Answer (yes or no):"""

    else:
        raise ValueError(f"Unsupported task type: {task_type}")