# src/utils.py

import re

def parse_prediction(text):
    text = text.lower().strip()

    match = re.search(r"[1-4]", text)
    if match:
        return int(match.group())

    if "shadow" in text:
        return 1
    if "obstruction" in text:
        return 2
    if "dirty" in text:
        return 3
    if "clear" in text:
        return 4

    return None
