import os
import ssl
import urllib.request
import zipfile
from pathlib import Path

import polars as pl
import truststore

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
