from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoModel
)
import torch

def load_hf_seq_seq_model(model_name):
    return AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16)

def load_hf_classification_model(model_name):
    return AutoModelForSequenceClassification.from_pretrained(
                model_name
            )

def load_decoder_model(model_name):
    return AutoModelForCausalLM.from_pretrained(model_name)

def load_encoder_model(model_name):
    return AutoModel.from_pretrained(model_name)