from transformers import pipeline
import torch

device = 0 if torch.cuda.is_available() else -1

classifier = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device=device
)

def classify(prompt):
    output = classifier(
        prompt,
        max_new_tokens=5,
        do_sample=False
    )
    return output[0]["generated_text"].strip()
