import os
import random
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================
# LOAD CLIP MODEL
# ==============================
print("Loading CLIP model...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# ==============================
# LOAD DATASET (BALANCED TRAIN)
# ==============================
def load_dataset_balanced(base_path):
    classes = sorted(os.listdir(base_path))
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    class_images = {}

    for cls_name in classes:
        cls_folder = os.path.join(base_path, cls_name)
        images = [
            (os.path.join(cls_folder, img), class_to_idx[cls_name])
            for img in os.listdir(cls_folder)
        ]
        class_images[cls_name] = images

    # menor classe
    min_size = min(len(v) for v in class_images.values())
    print(f"Balancing training set to {min_size} samples per class")

    balanced_data = []
    for cls_name in classes:
        balanced_data.extend(random.sample(class_images[cls_name], min_size))

    return balanced_data, classes


# ==============================
# LOAD TEST (NO BALANCE)
# ==============================
def load_dataset(base_path):
    data = []
    classes = sorted(os.listdir(base_path))
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    for cls_name in classes:
        cls_folder = os.path.join(base_path, cls_name)
        for img_name in os.listdir(cls_folder):
            img_path = os.path.join(cls_folder, img_name)
            data.append((img_path, class_to_idx[cls_name]))

    return data, classes


# ==============================
# EXTRACT EMBEDDINGS
# ==============================
def extract_embeddings(data):
    embeddings = []
    labels = []

    for img_path, label in tqdm(data):
        image = Image.open(img_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

        embeddings.append(image_features.cpu().numpy().flatten())
        labels.append(label)

    return np.array(embeddings), np.array(labels)


# ==============================
# MAIN
# ==============================
def main():
    print("Loading balanced validation set...")
    val_data, classes = load_dataset_balanced("val")

    print("Loading test set...")
    test_data, _ = load_dataset("test")

    print("Extracting VAL embeddings...")
    X_train, y_train = extract_embeddings(val_data)

    print("Extracting TEST embeddings...")
    X_test, y_test = extract_embeddings(test_data)

    print("Training Logistic Regression...")
    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=0.1,
        solver="lbfgs"
    )
    clf.fit(X_train, y_train)

    print("Predicting...")
    y_pred = clf.predict(X_test)

    print("\n===== RESULTS =====")
    print("F1 Macro:", f1_score(y_test, y_pred, average="macro"))
    print("F1 Weighted:", f1_score(y_test, y_pred, average="weighted"))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
