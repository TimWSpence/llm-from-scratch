from loader import create_dataloader_v1
import tokenizer
import torch
import gpt


def main():

    with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    dataloader = create_dataloader_v1(
        raw_text, batch_size=1, max_length=4, stride=1, shuffle=False
    )
    data_iter = iter(dataloader)
    first_batch = next(data_iter)
    print(first_batch)


def ch4():
    t = tokenizer.gpt2BPETokenizer()
    batch = []
    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"
    batch.append(torch.tensor(t.encode(txt1)))
    batch.append(torch.tensor(t.encode(txt2)))
    batch = torch.stack(batch, dim=0)
    print(batch)

    torch.manual_seed(123)
    model = gpt.DummyGPTModel(gpt.GPT_CONFIG_124M)
    logits = model(batch)
    print("Output shape:", logits.shape)
    print(logits)


if __name__ == "__main__":
    ch4()
