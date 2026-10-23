import re


def tokenize(s: str) -> list[str]:
    tokens = re.split(r'([,.:;?_!"()\']|--|\s)', s)
    return [t for t in tokens if t.strip()]
