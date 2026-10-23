from tokenizer import SimpleTokenizerV1, verdictTokenizer


def main():
    tokenizer = verdictTokenizer()
    text = """"It's the last he painted, you know,"
    Mrs. Gisburn said with pardonable pride."""
    ids = tokenizer.encode(text)
    print(tokenizer.decode(ids))


if __name__ == "__main__":
    main()
