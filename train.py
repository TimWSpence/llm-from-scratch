import tokenizer


def basic_training():
    tok = tokenizer.gpt2BPETokenizer()

    with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
        data = f.read()

    tokens = tok.encode(data)

    total_characters = len(data)
    total_tokens = len(tokens)
    print(f"Total characters: {total_characters}")
    print(f"Total tokens: {total_tokens}")
