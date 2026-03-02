from transformers import pipeline
from PIL import Image
import torch

device = 0 if torch.cuda.is_available() else -1

captioner = pipeline(
    "image-to-text",   # ← CORRETO para transformers 4.x
    model="Salesforce/blip-image-captioning-base",
    device=device
)

def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    result = captioner(image)
    return result[0]["generated_text"]
