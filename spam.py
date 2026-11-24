import os
import ssl
import urllib.request
import zipfile
from pathlib import Path

import polars as pl
import torch
import truststore
from torch.utils.data import DataLoader, Dataset

import gpt_download
import tokenizer as tok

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


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter
):

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Ep {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

        train_accuracy = calc_accuracy_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )

        print(f"Training accuracy: {train_accuracy * 100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def classify_review(text, model, tokenizer, device, max_length, pad_token_id=50256):
    model.eval()

    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]

    input_ids = input_ids[: min(max_length, supported_context_length)]
    input_ids += [pad_token_id] * (max_length - len(input_ids))

    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()

    return "spam" if predicted_label == 1 else "not spam"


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

    import time

    start_time = time.time()
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    num_epochs = 5
    _train_losses, _val_losses, _train_accs, _val_accs, _examples_seen = (
        train_classifier_simple(
            model,
            train_loader,
            val_loader,
            optimizer,
            device,
            num_epochs=num_epochs,
            eval_freq=50,
            eval_iter=5,
        )
    )
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    train_accuracy = calc_accuracy_loader(train_loader, model, device)
    val_accuracy = calc_accuracy_loader(val_loader, model, device)
    test_accuracy = calc_accuracy_loader(test_loader, model, device)
    print(f"Training accuracy: {train_accuracy * 100:.2f}%")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    Path("data/models/spam").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), "data/models/spam/spam_classifier.pth")
    # model_state_dict = torch.load("data/models/spam/spam_classifier.pth", map_location=device)
    # model.load_state_dict(model_state_dict)

    text_1 = (
        "You are a winner you have been specially"
        " selected to receive $1000 cash or a $2000 award."
    )
    print(
        classify_review(
            text_1, model, tokenizer, device, max_length=train_dataset.max_length
        )
    )

    text_2 = (
        "Hey, just wanted to check if we're still on for dinner tonight? Let me know!"
    )
    print(
        classify_review(
            text_2, model, tokenizer, device, max_length=train_dataset.max_length
        )
    )
