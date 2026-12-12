
# ============================================================
# 📚 UNIVERSAL NLP DATASET REGISTRY
# ============================================================

AVAILABLE_DATASETS = {

    # ========================================================
    # 📝 Summarization
    # ========================================================
    "summarization": [
        {
            "name": "cnn_dailymail",
            "hf_id": "cnn_dailymail",
            "config": "3.0.0",
            "input_field": "article",
            "target_field": "highlights",
            "metric": "rouge"
        },
        {
            "name": "xsum",
            "hf_id": "xsum",
            "config": None,
            "input_field": "document",
            "target_field": "summary",
            "metric": "rouge"
        },
        {
            "name": "samsum",
            "hf_id": "samsum",
            "config": None,
            "input_field": "dialogue",
            "target_field": "summary",
            "metric": "rouge"
        }
    ],

    # ========================================================
    # 🌍 Translation
    # ========================================================
    "translation": [
        {
            "name": "samanantar_en_ml",
            "hf_id": "ai4bharat/samanantar",
            "config": "ml",
            "input_field": "translation",
            "source_lang": "en",
            "target_lang": "ml",
            "metric": "bleu"
        },
        {
            "name": "wmt14_en_de",
            "hf_id": "wmt14",
            "config": "de-en",
            "input_field": "translation",
            "source_lang": "en",
            "target_lang": "de",
            "metric": "bleu"
        },
        {
            "name": "opus_books_en_fr",
            "hf_id": "opus_books",
            "config": "en-fr",
            "input_field": "translation",
            "source_lang": "en",
            "target_lang": "fr",
            "metric": "bleu"
        }
    ],

    # ========================================================
    # ❓ Question Answering
    # ========================================================
    "question_answering": [
        {
            "name": "squad_v1",
            "hf_id": "squad",
            "config": None,
            "context_field": "context",
            "question_field": "question",
            "answer_field": "answers",
            "metric": "squad"
        },
        {
            "name": "squad_v2",
            "hf_id": "squad_v2",
            "config": None,
            "context_field": "context",
            "question_field": "question",
            "answer_field": "answers",
            "metric": "squad_v2"
        }
    ],

    # ========================================================
    # 🏷️ Text Classification
    # ========================================================
    "text_classification": [
        {
            "name": "ag_news",
            "hf_id": "ag_news",
            "config": None,
            "input_field": "text",
            "target_field": "label",
            "metric": "accuracy"
        },
        {
            "name": "imdb",
            "hf_id": "imdb",
            "config": None,
            "input_field": "text",
            "target_field": "label",
            "metric": "accuracy"
        },
        {
            "name": "sst2",
            "hf_id": "glue",
            "config": "sst2",
            "input_field": "sentence",
            "target_field": "label",
            "metric": "accuracy"
        }
    ],

    # ========================================================
    # 🧠 Natural Language Inference
    # ========================================================
    "nli": [
        {
            "name": "mnli",
            "hf_id": "glue",
            "config": "mnli",
            "premise_field": "premise",
            "hypothesis_field": "hypothesis",
            "target_field": "label",
            "metric": "accuracy"
        }
    ],

    # ========================================================
    # 💬 Dialogue / Instruction Following
    # ========================================================
    "instruction_tuning": [
        {
            "name": "alpaca",
            "hf_id": "tatsu-lab/alpaca",
            "config": None,
            "input_field": "instruction",
            "output_field": "output",
            "metric": "bleu"
        },
        {
        "name": "dolly_15k",
        "hf_id": "databricks/databricks-dolly-15k",
        "config": None,
        "instruction_field": "instruction",
        "context_field": "context",
        "output_field": "response",
        "category_field": "category",
        "metric": "bleu"
    }
    ],

    # ========================================================
    # 🧾 Paraphrasing
    # ========================================================
    "paraphrase": [
        {
            "name": "qqp",
            "hf_id": "glue",
            "config": "qqp",
            "question1_field": "question1",
            "question2_field": "question2",
            "target_field": "label",
            "metric": "accuracy"
        }
    ]
}
