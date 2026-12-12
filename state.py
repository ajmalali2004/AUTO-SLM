from typing import TypedDict,Optional,Any,List

class SLMGenState(TypedDict):
    
    domian:str
    task: str
    user_quary:Optional[str]
    dataset_name: str
    dataset: Any
    dataset_config: Optional[dict]
    
    auto_schema:Optional[dict]
    detected_input_field: Optional[str]
    detected_target_field: Optional[str]

    distillation_plan: dict

    clean_dataset: Any
    processed_dataset: Any

    tokenized_dataset: Any
    student_tokenizer: Any

    teacher_type: str
    teacher_model: str
    teacher_model_instance: Any
    teacher_tokenizer: Any

    teacher_logits: Any
    teacher_outputs: List[str]

    student_model: str
    student_model_instance: Any

    evaluation_plan: Optional[dict]

    evaluation_metrics: dict
    student_outputs: list

    save_path: str