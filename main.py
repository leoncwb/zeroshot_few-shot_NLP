# main.py

import os
from transformers import pipeline
from data_loader import load_dataset
from evaluation import evaluate
from tqdm import tqdm


def main(debug=False, limit=None):

    print("Loading dataset...")
    data = load_dataset("test")

    if limit:
        data = data[:limit]

    print("Loading CLIP zero-shot classifier...")
    classifier = pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32"
    )

    candidate_labels = [
        "a solar panel partially covered by shadow from trees or nearby structures",
        "a solar panel blocked by leaves, branches, debris or other objects",
        "a solar panel covered with dirt, dust, stains or mud",
        "a clean solar panel with no shadow, no dirt and no obstruction"
    ]

    y_true = []
    y_pred = []

    print("Starting inference...\n")

    for img_path, label in tqdm(data):

        result = classifier(
            img_path,
            candidate_labels=candidate_labels
        )
        # pega a label com maior score
        predicted_label = result[0]["label"]

        if predicted_label == candidate_labels[0]:
            pred = 1
        elif predicted_label == candidate_labels[1]:
            pred = 2
        elif predicted_label == candidate_labels[2]:
            pred = 3
        elif predicted_label == candidate_labels[3]:
            pred = 4
        else:
            pred = 0

        if debug:
            print("\n--------------------------------")
            print("IMAGE:", img_path)
            print("MODEL TOP RESULT:", result[0])
            print("PREDICTION:", pred)
            print("TRUE LABEL:", label)
            print("--------------------------------\n")

        y_true.append(label)
        y_pred.append(pred)

    print("\nEvaluation Results:\n")
    evaluate(y_true, y_pred)


if __name__ == "__main__":
    # 🔹 Teste rápido:
     main(debug=True, limit=20)

    # 🔹 Dataset completo:
    #main(debug=False, limit=None)
