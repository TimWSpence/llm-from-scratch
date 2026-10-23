from tokenizer import tokenize


def main():
    with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
        text = f.read()
        tokens = tokenize(text)
        print(len(tokens))


if __name__ == "__main__":
    main()
