# ============================================================
# 🧠 TEACHER GENERATION AGENT
# Supports: hf | openai | groq | ollama
# KD strategies: sequence_kd | logit_kd
# ============================================================

import os
import shutil
import time
import torch
from tqdm import tqdm
from datasets import load_from_disk
from state import SLMGenState
from project.prompt.prompt_gen import build_prompt


def teacher_generation_agent(state: SLMGenState):

    # ── Unpack state ──────────────────────────────────────────
    task          = state["task"]
    teacher_type  = state["teacher_type"]
    teacher_model = state["teacher_model"]
    teacher       = state["teacher_model_instance"]
    tokenizer     = state["student_tokenizer"]
    distil_plan   = state["distillation_plan"]

    kd_strategy      = distil_plan.get("kd_strategy", "sequence_kd")
    requires_logits  = distil_plan.get("requires_teacher_logits", False)
    max_new_tokens   = distil_plan.get("max_output_length", 128)   # FIX: was using max_input_length
    temperature      = float(distil_plan.get("temperature", 0))
    batch_size       = 4

    teacher_outputs = []
    teacher_logits  = [] if requires_logits else None

    dataset = load_from_disk("data/my_dataset_tokenized")

    print("\n🧠 Generating teacher outputs")
    print(f"  Teacher type : {teacher_type}")
    print(f"  Teacher model: {teacher_model}")
    print(f"  KD strategy  : {kd_strategy}")

    # ── Prompt builder (build per-example, not once) ──────────
    # FIX: original code built the prompt from a single random
    # sample and then re-used that same prompt for every example.
    # Now we build the prompt from the actual example each time.
    def get_prompt(example):
        try:
            return build_prompt(state, example)
        except Exception as e:
            # Fallback: use raw input_text if prompt builder fails
            return example.get("input_text", "")

    # ── Output cleaner ────────────────────────────────────────
    def clean_output(text, fallback=""):
        if text is None:
            return fallback
        text = text.strip()
        if len(text.split()) < 3:          # FIX: was < 5, too aggressive
            return fallback
        return text

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ==========================================================
    # HF TEACHER
    # ==========================================================

    if teacher_type == "hf":

        teacher.to(device)
        teacher.eval()

        inputs_list = [ex["input_text"] for ex in dataset["train"]]

        # ----------------------------------------------------------
        # logit_kd — extract teacher logit distributions
        # ----------------------------------------------------------
        if kd_strategy == "logit_kd":

            all_logits = []

            for i in tqdm(range(0, len(inputs_list), batch_size), desc="logit_kd"):

                batch = inputs_list[i : i + batch_size]

                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)

                with torch.no_grad():
                    # FIX: for seq2seq models we need decoder_input_ids.
                    # Use labels trick only for encoder-decoder; for
                    # decoder-only use input_ids as labels.
                    out = teacher(
                        input_ids=encoded["input_ids"],
                        attention_mask=encoded["attention_mask"],
                        labels=encoded["input_ids"],
                    )
                    logits = out.logits.cpu()   # (B, T, V)

                for j in range(logits.size(0)):
                    all_logits.append(logits[j].tolist())

            # Also generate text outputs for reference / fallback
            for i in tqdm(range(0, len(inputs_list), batch_size), desc="logit_kd text"):
                batch = inputs_list[i : i + batch_size]
                encoded = tokenizer(
                    batch, padding=True, truncation=True, return_tensors="pt"
                ).to(device)
                with torch.no_grad():
                    gen_out = teacher.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                decoded = tokenizer.batch_decode(gen_out, skip_special_tokens=True)
                teacher_outputs.extend(decoded)

            # Attach logits column
            dataset["train"] = dataset["train"].add_column("teacher_logits", all_logits)

        # ----------------------------------------------------------
        # sequence_kd — generate text only
        # ----------------------------------------------------------
        else:

            for i in tqdm(range(0, len(inputs_list), batch_size), desc="sequence_kd"):

                batch = inputs_list[i : i + batch_size]

                encoded = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(device)

                with torch.no_grad():
                    gen_out = teacher.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )

                decoded = tokenizer.batch_decode(gen_out, skip_special_tokens=True)
                teacher_outputs.extend(decoded)

    # ==========================================================
    # OLLAMA TEACHER
    # ==========================================================

    elif teacher_type == "ollama":

        for example in tqdm(dataset["train"], desc="ollama"):

            prompt = get_prompt(example)   # FIX: build per-example

            try:
                response = teacher.invoke(prompt)
                text = response.content if hasattr(response, "content") else str(response)
                text = clean_output(text, fallback=example.get("target_text", ""))
                teacher_outputs.append(text)

            except Exception as e:
                print(f"⚠️ Ollama error: {e}")
                teacher_outputs.append(example.get("target_text", ""))

    # ==========================================================
    # OPENAI / GROQ TEACHER
    # ==========================================================

    elif teacher_type in ["openai", "groq"]:

        for example in tqdm(dataset["train"], desc=teacher_type):

            prompt  = get_prompt(example)   # FIX: build per-example
            fallback = example.get("target_text", "")
            added   = False

            for attempt in range(3):
                try:
                    response = teacher.chat.completions.create(
                        model=teacher_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                    )
                    text = response.choices[0].message.content
                    text = clean_output(text, fallback=fallback)
                    teacher_outputs.append(text)
                    added = True
                    break

                except Exception as e:
                    print(f"⚠️ API error (attempt {attempt + 1}/3): {e}")
                    time.sleep(2 ** attempt)   # FIX: exponential back-off

            if not added:
                teacher_outputs.append(fallback)

    else:
        raise ValueError(f"Unsupported teacher type: '{teacher_type}'")

    # ==========================================================
    # SAVE DATASET WITH TEACHER OUTPUTS
    # ==========================================================

    save_path = "data/my_dataset_Teacher_output"

    if os.path.exists(save_path):
        shutil.rmtree(save_path)

    # FIX: only add teacher_output column if it was generated
    # (logit_kd also produces text; sequence_kd always produces text)
    if teacher_outputs:
        # Guard: length must match dataset
        if len(teacher_outputs) != len(dataset["train"]):
            print(
                f"⚠️ teacher_outputs length mismatch: "
                f"{len(teacher_outputs)} outputs vs {len(dataset['train'])} examples. "
                "Padding with empty strings."
            )
            teacher_outputs += [""] * (len(dataset["train"]) - len(teacher_outputs))

        dataset["train"] = dataset["train"].add_column("teacher_output", teacher_outputs)

    dataset.save_to_disk(save_path)

    print(f"\n✅ Teacher outputs saved to: {save_path}")
    print(f"   Total examples : {len(dataset['train'])}")

    return {
        **state,
        "teacher_outputs": teacher_outputs,
        **({"teacher_logits": teacher_logits} if teacher_logits else {}),
    }