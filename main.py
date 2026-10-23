from tokenizer import verdictTokenizer


def main():
    tokenizer = verdictTokenizer()

    text1 = "Hello, do you like tea?"
    text2 = "In the sunlit terraces of the palace."
    text = " <|endoftext|> ".join((text1, text2))
    print(tokenizer.decode(tokenizer.encode(text)))


if __name__ == "__main__":
    main()
