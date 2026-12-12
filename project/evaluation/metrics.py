
import evaluate

from state import SLMGenState


def evaluation_tool_agent(state: SLMGenState) -> SLMGenState:

    plan        = state["evaluation_plan"]
    metric_name = plan["metric"]
    predictions = state["student_outputs"]
    dataset     = state["processed_dataset"]

    # Prefer validation split
    eval_split = dataset.get("validation", dataset["train"])
    references = [ex["target_text"] for ex in eval_split]

    # Align lengths (inference may have run on a different split size)
    min_len      = min(len(predictions), len(references))
    predictions  = predictions[:min_len]
    references   = references[:min_len]

    print(f"\n⚙️  Evaluation  metric={metric_name}  n={min_len}")

    metric  = evaluate.load(metric_name)
    results = {}

    if metric_name == "rouge":
        results = metric.compute(predictions=predictions, references=references)

    elif metric_name == "bleu":
        results = metric.compute(
            predictions=predictions,
            references=[[r] for r in references],
        )

    elif metric_name == "accuracy":
        # For classification the student may output a string label or a number
        def _norm(v):
            return str(v).strip().lower()

        preds_norm = [_norm(p) for p in predictions]
        refs_norm  = [_norm(r) for r in references]
        results    = metric.compute(predictions=preds_norm, references=refs_norm)

    elif metric_name in ("squad", "squad_v2"):
        preds_fmt = [{"id": str(i), "prediction_text": p} for i, p in enumerate(predictions)]
        refs_fmt  = [
            {"id": str(i), "answers": {"text": [r], "answer_start": [0]}}
            for i, r in enumerate(references)
        ]
        results = metric.compute(predictions=preds_fmt, references=refs_fmt)

    else:
        raise ValueError(f"Unsupported metric: '{metric_name}'")

    print("\n📈 Evaluation Results")
    for k, v in results.items():
        print(f"   {k:30s}: {v}")

    return {**state, "evaluation_metrics": results}
