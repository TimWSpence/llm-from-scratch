import torch

import gpt
import loader
import tokenizer


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten(0, 1)
    )
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break

    return total_loss / num_batches


def basic_training():
    MODIFIED_GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 256,  # reduced this for sake of training on laptop
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.1,
        "qkv_bias": False,
    }

    tok = tokenizer.gpt2BPETokenizer()

    with open("data/the-verdict.txt", "r", encoding="utf-8") as f:
        data = f.read()

    tokens = tok.encode(data)

    total_characters = len(data)
    total_tokens = len(tokens)
    print(f"Total characters: {total_characters}")
    print(f"Total tokens: {total_tokens}")

    train_ratio = 0.9
    split_idx = int(train_ratio * total_characters)
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    train_dataloader = loader.create_dataloader_v1(
        train_data,
        batch_size=2,
        max_length=MODIFIED_GPT_CONFIG_124M["context_length"],
        stride=MODIFIED_GPT_CONFIG_124M["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0,
    )

    val_dataloader = loader.create_dataloader_v1(
        val_data,
        batch_size=2,
        max_length=MODIFIED_GPT_CONFIG_124M["context_length"],
        stride=MODIFIED_GPT_CONFIG_124M["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0,
    )

    model = gpt.GPTModel(MODIFIED_GPT_CONFIG_124M)

    device = torch.device("mps" if torch.cuda.is_available() else "cpu")
    model.to(device)
    with torch.no_grad():
        train_loss = calc_loss_loader(train_dataloader, model, device)
        val_loss = calc_loss_loader(val_dataloader, model, device)
    print(f"Training loss: {train_loss:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
