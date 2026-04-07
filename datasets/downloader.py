"""
Dataset Downloader — Email Spam Detection System
Downloads, extracts, and normalizes datasets to common schema: {id, text, label, source}
Usage: uv run python -m datasets.downloader [--dataset sms_spam]
"""

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests
import yaml
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import ACTIVE_DATASET, DATASETS_CONFIG, PROCESSED_DIR, RAW_DIR

console = Console()


def load_registry() -> dict:
    with open(DATASETS_CONFIG) as f:
        return yaml.safe_load(f)


def _download_file(url: str, dest: Path, label: str) -> bool:
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn(f"[cyan]Downloading {label}..."),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("download", total=100)
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        progress.update(task, completed=int(downloaded / total * 100))
        return True
    except Exception as e:
        console.print(f"[red]Download failed: {e}")
        return False


def download_sms_spam(config: dict) -> pd.DataFrame:
    dest_zip = RAW_DIR / "sms_spam.zip"
    dest_tsv = RAW_DIR / config["filename"]

    if dest_tsv.exists():
        console.print("[yellow]SMS Spam already downloaded, loading from cache...")
    else:
        if not _download_file(config["url"], dest_zip, "SMS Spam Collection"):
            return pd.DataFrame()
        with zipfile.ZipFile(dest_zip) as z:
            z.extractall(RAW_DIR)
        console.print("[green]✓ SMS Spam extracted")

    df = pd.read_csv(
        dest_tsv,
        sep=config["separator"],
        header=None,
        names=config["col_names"],
        encoding="latin-1",
    )
    df["label"] = df["label"].map(config["label_map"])
    df["source"] = "sms_spam"
    df["id"] = df.index.astype(str)
    return df[["id", "text", "label", "source"]]


def download_spam_assassin(config: dict) -> pd.DataFrame:
    """
    SpamAssassin has multiple tar.bz2 files per category.
    We download the index page and parse available files.
    For simplicity, we download the two most common ones.
    """
    base_url = "https://spamassassin.apache.org/old/publiccorpus"
    files = {
        "spam": "20050311_spam_2.tar.bz2",
        "ham": "20030228_easy_ham.tar.bz2",
    }
    records = []

    for label_name, filename in files.items():
        dest = RAW_DIR / filename
        label_val = config["label_map"][label_name]

        if not dest.exists():
            url = f"{base_url}/{filename}"
            if not _download_file(url, dest, f"SpamAssassin {label_name}"):
                continue

        import tarfile

        with tarfile.open(dest, "r:bz2") as tar:
            for member in tar.getmembers():
                if member.isfile():
                    try:
                        f = tar.extractfile(member)
                        if f:
                            raw = f.read().decode("latin-1", errors="ignore")
                            # Strip email headers — take body only
                            parts = raw.split("\n\n", 1)
                            body = parts[1] if len(parts) > 1 else raw
                            records.append(
                                {
                                    "id": member.name,
                                    "text": body[:2000],
                                    "label": label_val,
                                    "source": "spam_assassin",
                                }
                            )
                    except Exception:
                        continue

    console.print(f"[green]✓ SpamAssassin loaded {len(records)} emails")
    return pd.DataFrame(records)


def normalize_and_save(df: pd.DataFrame, dataset_key: str) -> Path:
    if df.empty:
        console.print(f"[red]No data to save for {dataset_key}")
        return Path()

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 5].reset_index(drop=True)

    out_path = PROCESSED_DIR / f"{dataset_key}.parquet"
    df.to_parquet(out_path, index=False)
    console.print(f"[green]✓ Saved {len(df)} records → {out_path}")
    return out_path


def load_dataset(dataset_key: str | None = None) -> pd.DataFrame:
    key = dataset_key or ACTIVE_DATASET
    path = PROCESSED_DIR / f"{key}.parquet"
    if not path.exists():
        console.print(
            f"[yellow]Dataset '{key}' not found. Run: uv run python -m datasets.downloader --dataset {key}"
        )
        return pd.DataFrame()
    return pd.read_parquet(path)


def print_summary(df: pd.DataFrame, name: str) -> None:
    table = Table(title=f"[bold teal]{name} Summary[/]")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total emails", str(len(df)))
    table.add_row("Spam", str((df["label"] == 1).sum()))
    table.add_row("Ham", str((df["label"] == 0).sum()))
    table.add_row("Spam %", f"{(df['label'] == 1).mean() * 100:.1f}%")
    table.add_row("Avg text length", f"{df['text'].str.len().mean():.0f} chars")
    console.print(table)


DOWNLOADERS = {
    "sms_spam": download_sms_spam,
    "spam_assassin": download_spam_assassin,
}


def main():
    parser = argparse.ArgumentParser(description="Download and prepare spam datasets")
    parser.add_argument(
        "--dataset",
        default=ACTIVE_DATASET,
        choices=[*list(DOWNLOADERS.keys()), "all"],
        help="Dataset to download (default: active from config)",
    )
    args = parser.parse_args()

    registry = load_registry()
    targets = list(DOWNLOADERS.keys()) if args.dataset == "all" else [args.dataset]

    for key in targets:
        console.rule(f"[bold cyan]{key}")
        config = registry["datasets"].get(key, {})
        downloader = DOWNLOADERS.get(key)
        if not downloader:
            console.print(f"[yellow]Downloader for '{key}' not yet implemented, skipping.")
            continue
        df = downloader(config)
        normalize_and_save(df, key)
        if not df.empty:
            print_summary(df, key)

    console.print("\n[bold green]✓ All done. Datasets ready in data/processed/")


if __name__ == "__main__":
    main()
