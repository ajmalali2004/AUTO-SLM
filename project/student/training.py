# ============================================================
# 🎓 STUDENT TRAINING AGENT
# Supports:
#   - sequence_kd  : Train on teacher-generated text (cross-entropy)
#   - logit_kd     : Train with KL-divergence on teacher logits
# ============================================================

import os
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm
from state import SLMGenState


# ============================================================
# 🔧 HELPERS
# ============================================================

def load_student_model(student_model: str, task: str):
    """Load the appropriate student model based on task type."""
    config = AutoConfig.from_pretrained(student_model)

    if task in ["text_classification", "nli", "paraphrase"]:
        model = AutoModelForSequenceClassification.from_pretrained(student_model)

    elif config.is_encoder_decoder:
        # Seq2Seq (e.g. T5, BART) — best for summarization, translation, QA
        model = AutoModelForSeq2SeqLM.from_pretrained(student_model)

    elif getattr(config, "is_decoder", False):
        # Decoder-only (e.g. GPT-2)
        model = AutoModelForCausalLM.from_pretrained(student_model)

    else:
        raise ValueError(
            f"Cannot determine model architecture for '{student_model}'. "
            "Please use an encoder-decoder, decoder-only, or classification model."
        )

    return model


def sequence_kd_loss(student_logits, labels, pad_token_id=-100):
    """
    Standard cross-entropy loss on teacher-generated labels.
    Used when kd_strategy == 'sequence_kd'.
    """
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    # student_logits: (B, T, V) → reshape to (B*T, V)
    vocab_size = student_logits.size(-1)
    loss = loss_fn(student_logits.view(-1, vocab_size), labels.view(-1))
    return loss


def logit_kd_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.5, pad_token_id=-100):
    """
    KL-divergence loss between student and teacher distributions,
    blended with cross-entropy on ground-truth labels.
    Used when kd_strategy == 'logit_kd'.

    loss = alpha * KL(teacher || student) + (1 - alpha) * CE(student, labels)
    """
    T = temperature

    # --- KL divergence ---
    student_log_probs = F.log_softmax(student_logits / T, dim=-1)
    teacher_probs = F.softmax(teacher_logits / T, dim=-1)

    # KLDivLoss expects log-probabilities for input, probabilities for target
    kl_loss = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="batchmean"
    ) * (T ** 2)

    # --- Cross-entropy on ground-truth labels ---
    ce_loss = sequence_kd_loss(student_logits, labels, pad_token_id=pad_token_id)

    return alpha * kl_loss + (1 - alpha) * ce_loss


# ============================================================
# 🎓 MAIN TRAINING AGENT
# ============================================================

def student_training_agent(state: SLMGenState):
    """
    Trains the student model using knowledge distillation.

    Reads:
      - distillation_plan  → kd_strategy, temperature, alpha, etc.
      - student_model      → HuggingFace model name/path
      - student_tokenizer  → already-loaded tokenizer
      - teacher_outputs    → list of teacher-generated strings (sequence_kd)
      - teacher_logits     → teacher logit tensors (logit_kd)

    Writes trained model to: data/student_model_output/
    Updates state with: student_model_instance, save_path
    """

    # ── Unpack state ──────────────────────────────────────────
    plan          = state["distillation_plan"]
    student_name  = state["student_model"]
    task          = state["task"]
    tokenizer     = state["student_tokenizer"]

    kd_strategy        = plan.get("kd_strategy", "sequence_kd")
    temperature        = float(plan.get("temperature", 2.0))
    alpha              = float(plan.get("alpha", 0.5))
    max_input_length   = int(plan.get("max_input_length", 128))
    max_output_length  = int(plan.get("max_output_length", 128))
    requires_logits    = plan.get("requires_teacher_logits", False)

    # Training hyper-parameters (sensible defaults)
    num_epochs   = int(plan.get("num_epochs",   3))
    batch_size   = int(plan.get("batch_size",   8))
    lr           = float(plan.get("learning_rate", 5e-5))
    warmup_steps = int(plan.get("warmup_steps", 100))
    save_path    = "data/student_model_output"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n🎓 Student Training Agent")
    print(f"  Student model  : {student_name}")
    print(f"  KD strategy    : {kd_strategy}")
    print(f"  Device         : {device}")
    print(f"  Epochs         : {num_epochs}")
    print(f"  Batch size     : {batch_size}")
    print(f"  Learning rate  : {lr}")

    # ── Load dataset (with teacher outputs already attached) ──
    dataset = load_from_disk("data/my_dataset_Teacher_output")
    train_data = dataset["train"]

    # ── Attach teacher_output as labels if sequence_kd ────────
    if kd_strategy == "sequence_kd":
        # Re-tokenize teacher_output into labels
        def attach_teacher_labels(example):
            teacher_text = example.get("teacher_output", example.get("target_text", ""))
            teacher_enc  = tokenizer(
                teacher_text,
                max_length=max_output_length,
                truncation=True,
                padding="max_length",
            )
            ids = teacher_enc["input_ids"]
            # Mask padding tokens from loss
            ids = [t if t != tokenizer.pad_token_id else -100 for t in ids]
            example["labels"] = ids
            return example

        train_data = train_data.map(attach_teacher_labels)

    # ── Convert to PyTorch tensors ─────────────────────────────
    train_data.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
        + (["teacher_logits"] if requires_logits and kd_strategy == "logit_kd" else []),
    )

    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    # ── Load student model ─────────────────────────────────────
    model = load_student_model(student_name, task)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.to(device)
    model.train()

    # ── Optimizer & scheduler ─────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = len(loader) * num_epochs
    scheduler  = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else -100

    # ── Training loop ──────────────────────────────────────────
    for epoch in range(1, num_epochs + 1):

        epoch_loss = 0.0
        num_batches = 0

        progress = tqdm(loader, desc=f"Epoch {epoch}/{num_epochs}")

        for batch in progress:

            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            optimizer.zero_grad()

            # ── sequence_kd: plain cross-entropy on teacher text ──
            if kd_strategy == "sequence_kd":

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss   # HF computes CE loss automatically

            # ── logit_kd: KL div + CE blended loss ────────────────
            elif kd_strategy == "logit_kd":

                teacher_logits_batch = batch["teacher_logits"].to(device)  # (B, T, V)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                student_logits = outputs.logits  # (B, T, V)

                # Align sequence lengths (teacher logits may differ)
                min_len = min(student_logits.size(1), teacher_logits_batch.size(1))
                student_logits        = student_logits[:, :min_len, :]
                teacher_logits_batch  = teacher_logits_batch[:, :min_len, :]
                labels_trimmed        = labels[:, :min_len]

                loss = logit_kd_loss(
                    student_logits,
                    teacher_logits_batch,
                    labels_trimmed,
                    temperature=temperature,
                    alpha=alpha,
                    pad_token_id=pad_id,
                )

            else:
                raise ValueError(f"Unsupported kd_strategy: {kd_strategy}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss  += loss.item()
            num_batches += 1

            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(num_batches, 1)
        print(f"\n📉 Epoch {epoch} — Avg Loss: {avg_loss:.4f}")

    # ── Save model & tokenizer ────────────────────────────────
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    os.makedirs(save_path, exist_ok=True)

    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    print(f"\n✅ Student model saved to: {save_path}")

    return {
        **state,
        "student_model_instance": model,
        "save_path": save_path,
    }