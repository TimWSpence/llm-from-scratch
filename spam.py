import os
import ssl
import urllib.request
import zipfile
from pathlib import Path

import polars as pl
import torch
import truststore
from torch.utils.data import DataLoader, Dataset

import tokenizer as tok
import gpt_download

extracted_path = "data/sms_spam_collection"
data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"


def download_and_unzip_spam_data():
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_path = "/tmp/sms_spam_collection.zip"

    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with (
        urllib.request.urlopen(url, context=context) as response,
        open(zip_path, "wb") as out_file,
    ):
        out_file.write(response.read())
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)
    # Unzips the file
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)

    print(f"File downloaded and saved as {data_file_path}")


def analysis():
    df = pl.read_csv(
        data_file_path,
        separator="\t",
        has_header=False,
        new_columns=["Label", "Text"],
        quote_char=None,
    )

    print(df.select(pl.col("Label").value_counts()))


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


def random_split(df, train_ratio, validation_ratio):
    shuffled = df.sample(fraction=1, shuffle=True, seed=42)
    n_train = int(df.height * 0.8)
    n_val = int(df.height * 0.1)

    train_df = shuffled.slice(0, n_train)
    val_df = shuffled.slice(n_train, n_val)
    test_df = shuffled.slice(n_train + n_val)

    return train_df, val_df, test_df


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


def train():
    torch.manual_seed(123)
    tokenizer = tok.gpt2BPETokenizer()

    df = pl.read_csv(
        data_file_path,
        separator="\t",
        has_header=False,
        new_columns=["Label", "Text"],
        quote_char=None,
    )

    balanced = create_balanced_dataset(df)

    balanced = balanced.with_columns(
        pl.col("Label").replace_strict({"ham": 0, "spam": 1})
    )

    train_df, validation_df, test_df = random_split(balanced, 0.7, 0.1)

    train_df.write_csv("data/sms_spam_collection/train.csv")
    validation_df.write_csv("data/sms_spam_collection/validation.csv")
    test_df.write_csv("data/sms_spam_collection/test.csv")

    train_dataset = SpamDataset("data/sms_spam_collection/train.csv", tokenizer)
    validation_dataset = SpamDataset(
        "data/sms_spam_collection/validation.csv",
        tokenizer,
        max_length=train_dataset.max_length,
    )
    test_dataset = SpamDataset(
        "data/sms_spam_collection/test.csv",
        tokenizer,
        max_length=train_dataset.max_length,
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
        dataset=validation_dataset,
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

    model = gpt_download.getGP2Model()

    for param in model.parameters():
        param.requires_grad = False

    num_classes = 2
    # This will have required_grad=True by default, which is what we want for the new layer
    model.out_head = torch.nn.Linear(
        in_features=model.config["emb_dim"], out_features=num_classes
    )

    # Make final transformer and norm trainable
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True

    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    model.to(device)
    train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=10)
    val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=10)
    test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=10)

    print(f"Training accuracy: {train_accuracy * 100:.2f}%")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
