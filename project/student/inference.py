# ============================================================
# 🤖 STUDENT INFERENCE AGENT
# Runs the trained student model on the evaluation split
# ============================================================

import torch
from tqdm import tqdm

from state import SLMGenState


def student_inference_agent(state: SLMGenState) -> SLMGenState:

    model     = state["student_model_instance"]
    tokenizer = state["student_tokenizer"]
    dataset   = state["processed_dataset"]
    plan      = state["distillation_plan"]

    max_new_tokens = int(plan.get("max_output_length", 128))
    device         = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    # Prefer validation split; fall back to train
    eval_split = dataset.get("validation", dataset["train"])

    predictions: list[str] = []

    print(f"\n🤖 Student Inference  ({len(eval_split)} examples)")

    for example in tqdm(eval_split, desc="Inference"):

        enc = tokenizer(
            example["input_text"],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=int(plan.get("max_input_length", 128)),
        ).to(device)

        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)

        text = tokenizer.decode(out[0], skip_special_tokens=True)
        predictions.append(text)

    print(f"✅ Inference complete  ({len(predictions)} predictions)")

    return {**state, "student_outputs": predictions}