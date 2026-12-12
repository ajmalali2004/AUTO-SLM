
import json
from project.models.ollama_llm import create_ollama_chat
from langchain_core.prompts import PromptTemplate
from state import SLMGenState
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------------
# Planner for knowledge distillation strategy
# --------------------------------------------------------

planner_llm = create_ollama_chat(temp = 0)

PLANNING_PROMPT = PromptTemplate(
    input_variables=[
        "task",
        "teacher_type",
        "teacher_model",
        "student_model"
    ],
    template="""
You are an expert AI distillation planner.

Task: {task}

Teacher type: {teacher_type}
Teacher model: {teacher_model}

Student model: {student_model}

Decide the best knowledge distillation strategy.

Rules:

1. If teacher exposes logits (HF model) → prefer logit_kd
2. If teacher is API model → use sequence_kd
3. If teacher and student have different vocab size → use sequence_kd

Return JSON ONLY:

{{
 "kd_strategy": "logit_kd | sequence_kd,
 "requires_teacher_logits": true/false,
 "tokenization": "student_only | shared",
 "loss_function": "...",
 "temperature": number,
 "alpha": number,
 "max_input_length": number,
 "max_output_length": number
}}

Do not explain.
Return JSON only.
"""
)

def distillation_planner_agent(state: SLMGenState):

    chain = (
        PLANNING_PROMPT
        | planner_llm
        | StrOutputParser()
    )

    response = chain.invoke({
        "task": state["task"],
        "teacher_type": state["teacher_type"],
        "teacher_model": state["teacher_model"],
        "student_model": state["student_model"]
    })

    try:
        plan = json.loads(response)
    except:
        raise ValueError("Planner returned invalid JSON")

    print("\n🧠 Distillation Plan")
    print(plan)

    return {
        **state,
        "distillation_plan": plan
    }

