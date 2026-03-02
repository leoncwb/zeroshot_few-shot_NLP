# src/prompt_builder.py

def build_zero_shot_prompt(description):
    return f"""
You are an expert in photovoltaic inspection.

Classify the solar panel condition:

1 - Shadow
2 - Obstruction
3 - Dirty
4 - Clear

Return only the number.

Description:
{description}

Answer:
"""
