# Training a spam classifier but using the hugging face supplied GPT
import polars as pl
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2Model, GPT2Tokenizer
from torch import nn

import spam

MANUAL_SEED = 123


class GPT2SpamClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.classifier = torch.nn.Linear(
            backbone.config.n_embd,
            2,
        )

    def forward(self, input_ids):
        outputs = self.backbone(
            input_ids=input_ids,
            use_cache=False,
        )

        return self.classifier(outputs.last_hidden_state)


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pl.read_csv(csv_file)

        self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]

        if max_length is None:
            self.max_length = self.get_longest_encoded_length()
        else:
            self.max_length = max_length

            self.encoded_texts = [
                text[: self.max_length] for text in self.encoded_texts
            ]

        self.encoded_texts = [
            encoded + [pad_token_id] * (self.max_length - len(encoded))
            for encoded in self.encoded_texts
        ]

    def __getitem__(self, idx):
        encoded = self.encoded_texts[idx]
        label = self.data.item(idx, "Label")
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.encoded_texts)

    def get_longest_encoded_length(self):
        return max(len(encoded) for encoded in self.encoded_texts)


def create_balanced_dataset(df: pl.DataFrame) -> pl.DataFrame:
    spam_subset = df.filter(pl.col("Label") == "spam")

    ham_subset = df.filter(pl.col("Label") == "ham").sample(
        n=spam_subset.height, seed=123
    )

    return pl.concat([ham_subset, spam_subset])


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)
            with torch.no_grad():
                logits = model(input_batch)[:, -1, :]
            predictions = torch.argmax(logits, dim=-1)
            correct_predictions += (predictions == target_batch).sum().item()
            num_examples += target_batch.shape[0]
        else:
            break

    return correct_predictions / num_examples if num_examples > 0 else 0.0


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0
    if len(data_loader) == 0:
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches if num_batches > 0 else float("nan")


def train():
    torch.manual_seed(MANUAL_SEED)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    backbone = GPT2Model.from_pretrained("gpt2")
    model = GPT2SpamClassifier(backbone)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    df = pl.read_csv(
        spam.data_file_path,
        separator="\t",
        has_header=False,
        new_columns=["Label", "Text"],
        quote_char=None,
    )

    balanced = create_balanced_dataset(df)

    balanced = balanced.with_columns(
        pl.col("Label").replace_strict({"ham": 0, "spam": 1})
    )

    train_df, remaining_df = train_test_split(
        balanced,
        test_size=0.2,
        random_state=MANUAL_SEED,
        stratify=balanced["Label"],
    )

    val_df, test_df = train_test_split(
        remaining_df,
        test_size=0.5,
        random_state=MANUAL_SEED,
        stratify=remaining_df["Label"],
    )

    train_df.write_csv("/tmp/train.csv")
    test_df.write_csv("/tmp/test.csv")
    val_df.write_csv("/tmp/val.csv")

    train_dataset = SpamDataset("/tmp/train.csv", tokenizer)
    test_dataset = SpamDataset(
        "/tmp/test.csv", tokenizer, max_length=train_dataset.max_length
    )
    val_dataset = SpamDataset(
        "/tmp/val.csv", tokenizer, max_length=train_dataset.max_length
    )

    num_workers = 0
    batch_size = 8

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )

    for parameter in model.backbone.h[-1].parameters():
        parameter.requires_grad = True

    for parameter in model.backbone.ln_f.parameters():
        parameter.requires_grad = True

    model.to(device)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=5e-5,
        weight_decay=0.01,
    )

    for epoch in range(3):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
