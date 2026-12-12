from state import SLMGenState

from project.data.data_registry import AVAILABLE_DATASETS
from project.data.selector import dataset_selector_agent
from project.data.loader import dataset_loader_agent
from project.planner.distillation import distillation_planner_agent
from project.data.fields import llm_field_detection_agent
from project.planner.prepeocessing import preprocessing_planner_agent
from project.data.preprocess import preprocessing_agent
from project.tokenization.tokenizer_agent import Tokenizer_agent
from project.teacher.loader import teacher_agent
from project.teacher.generation import teacher_generation_agent
from project.student.training import student_training_agent
from project.student.inference import student_inference_agent
from project.planner.evalution import evaluation_planner_agent
from project.evaluation.metrics import evaluation_tool_agent
dataset_options = AVAILABLE_DATASETS
slmstate:SLMGenState = {
    'task':"summarization",
    'user_quary':"i need to make a text summarization model",
    'dataset_name':None,
    'dataset':None,
    'distillation_plan':None,
    'teacher_type': "openai",
    'teacher_model':"gpt-4o-mini",
    #'teacher_type':"hf",
    #'teacher_model': "t5-base",
    'student_model':"t5-base"

}

slm_data_state = dataset_selector_agent(slmstate)
slm_data_loder_state = dataset_loader_agent(slm_data_state)
distillatio_planner_state = distillation_planner_agent(slm_data_loder_state)
feild_detect_state = llm_field_detection_agent(distillatio_planner_state)
preprocess_plannar_state = preprocessing_planner_agent(feild_detect_state)
preprocessed_state = preprocessing_agent(preprocess_plannar_state)
Tokenizer_state = Tokenizer_agent(preprocessed_state)
teacher_state = teacher_agent(Tokenizer_state)
teacher_out_state = teacher_generation_agent(teacher_state)
stu_train_state = student_training_agent(teacher_out_state)
infer_state = student_inference_agent(stu_train_state)
#eval_plan_state = evaluation_planner_agent(infer_state)
#eval_state = evaluation_tool_agent(eval_plan_state)
print("\n",stu_train_state)