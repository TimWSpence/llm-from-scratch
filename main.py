from tokenizer import gpt2BPETokenizer


def main():

    tokenizer = gpt2BPETokenizer()

    text = (
        "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
        "of someunknownPlace."
    )
    integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    strings = tokenizer.decode(integers)
    print(strings)


if __name__ == "__main__":
    main()
