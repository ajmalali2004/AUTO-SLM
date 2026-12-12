# ============================================================
# 🧠 TEACHER AGENT (LOAD MODEL ONLY)
# ============================================================

from groq import Groq
import torch
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from state import SLMGenState
from project.models.openaillm import chat_openai
from project.models.qrok_llm import chat_groq
from project.models.ollama_llm import create_ollama_chat
from project.models.huggingface_llm import (load_decoder_model,load_encoder_model,load_hf_classification_model,load_hf_seq_seq_model)
load_dotenv()

from transformers import (
    AutoConfig,
    AutoTokenizer
)

def teacher_agent(state: SLMGenState):

    teacher_type = state["teacher_type"]
    teacher_model = state["teacher_model"]
    task = state["task"]

    print("\n🧠 Teacher Agent")
    print("Teacher type:", teacher_type)
    print("Teacher model:", teacher_model)
    print("Task:", task)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # =====================================================
    # HF TEACHER
    # =====================================================

    if teacher_type == "hf":
        
        tokenizer = AutoTokenizer.from_pretrained(teacher_model)

        if task in ["text_classification", "nli", "paraphrase"]:

            model = load_hf_classification_model(teacher_model).to(device)

        else:
            config = AutoConfig.from_pretrained(teacher_model)
            if config.is_encoder_decoder:
                model = load_hf_seq_seq_model(teacher_model).to(device)
            elif hasattr(config, "is_decoder") and config.is_decoder:
                model = load_decoder_model(teacher_model)
            else:
                model = load_encoder_model(teacher_model)

        model.eval()

        return {
            **state,
            "teacher_model_instance": model,
            "teacher_tokenizer": tokenizer
        }

    # =====================================================
    # OPENAI
    # =====================================================

    elif teacher_type == "openai":

        client = chat_openai()

        return {
            **state,
            "teacher_model_instance": client
        }

    # =====================================================
    # GROQ
    # =====================================================

    elif teacher_type == "groq":

        client = chat_groq()

        return {
            **state,
            "teacher_model_instance": client
        }

    # =====================================================
    # OLLAMA
    # =====================================================

    elif teacher_type == "ollama":

        ollama_model = create_ollama_chat(temp=0)

        return {
            **state,
            "teacher_model_instance": ollama_model
        }

    else:
        raise ValueError("Unsupported teacher type")