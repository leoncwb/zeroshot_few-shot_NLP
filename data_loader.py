# src/data_loader.py

import os

LABEL_MAP = {
    "shadow": 1,
    "obstruction": 2,
    "dirty": 3,
    "clear": 4
}

def load_dataset(base_path):
    data = []

    for class_name in os.listdir(base_path):
        class_path = os.path.join(base_path, class_name)

        if not os.path.isdir(class_path):
            continue

        label = LABEL_MAP[class_name]

        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            data.append((img_path, label))

    return data
