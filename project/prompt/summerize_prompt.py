def summerize_prompt(example):
    prompt = f"""
                You are a helpful AI teacher.

                Summarize the following text:

                {example["input_text"]}
            """
    return prompt