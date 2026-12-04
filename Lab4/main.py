"""Train and evaluate one of the three Lab 4 translation models."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from rouge_score.rouge_scorer import RougeScorer

from dataset import PhoMTDataset, collate_fn
from model import Seq2seqLSTM
from vocab import Vocab


def locate_data(data_dir: Path):
    files = {}
    for split in ("train", "dev", "test"):
        matches = sorted(data_dir.rglob(f"*{split}.json"))
        if not matches:
            raise FileNotFoundError(f"Không tìm thấy file *{split}.json trong {data_dir}")
        files[split] = matches[0]
    return files


def evaluate(model, loader, device, scorer, max_length):
    model.eval()
    scores, examples = [], []
    for batch in loader:
        src, target = batch["english"].to(device), batch["vietnamese"].to(device)
        predictions = model.predict(src, max_length=max_length)
        refs = model.vocab.decode_sentence(target, "vietnamese")
        hypos = model.vocab.decode_sentence(predictions, "vietnamese")
        for ref, hypo in zip(refs, hypos):
            score = scorer.score(ref, hypo)["rougeL"].fmeasure
            scores.append(score)
            if len(examples) < 5:
                examples.append((ref, hypo, score))
    return (sum(scores) / max(len(scores), 1)), examples


def train_epoch(model, loader, optimizer, device, clip):
    model.train()
    total_loss, count = 0.0, 0
    for batch in loader:
        src, target = batch["english"].to(device), batch["vietnamese"].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(src, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
        count += 1
    return total_loss / max(count, 1)


def main():
    parser = argparse.ArgumentParser(description="Lab4: PhoMT English-to-Vietnamese LSTM")
    parser.add_argument("--model", choices=["baseline", "bahdanau", "luong"], default="bahdanau")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-decode-length", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ best_model.pth nếu file tồn tại")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = locate_data(args.data_dir)
    print(f"Model: {args.model} | device: {device}")
    print("Data:", ", ".join(f"{k}={v}" for k, v in files.items()))

    vocab = Vocab(files["train"])
    datasets = {split: PhoMTDataset(path, vocab) for split, path in files.items()}
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn),
        "dev": DataLoader(datasets["dev"], batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn),
        "test": DataLoader(datasets["test"], batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn),
    }

    attention = {"baseline": "none", "bahdanau": "bahdanau", "luong": "luong"}[args.model]
    model = Seq2seqLSTM(args.hidden_size, 3, 3, args.dropout, vocab, attention=attention).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    output_dir = args.output_dir / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score, best_epoch, stale_epochs = -1.0, 0, 0
    best_path = output_dir / "best_model.pth"
    start_epoch = 1

    if args.resume and best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        if checkpoint.get("model") != args.model:
            raise ValueError(f"Checkpoint thuộc mô hình {checkpoint.get('model')}, không phải {args.model}")
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        best_score = float(checkpoint.get("dev_rouge_l", -1.0))
        best_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = best_epoch + 1
        print(f"Resuming {args.model} from checkpoint epoch {best_epoch}; next epoch is {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, device, clip=1.0)
        dev_rouge, _ = evaluate(model, loaders["dev"], device, scorer, args.max_decode_length)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={loss:.4f} | dev_ROUGE-L={dev_rouge:.4f}")
        if dev_rouge > best_score:
            best_score, best_epoch, stale_epochs = dev_rouge, epoch, 0
            torch.save({"model_state": model.state_dict(), "model": args.model,
                        "hidden_size": args.hidden_size, "epoch": epoch,
                        "dev_rouge_l": dev_rouge,
                        "optimizer_state": optimizer.state_dict()}, best_path)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping: không cải thiện sau {args.patience} epoch.")
                break

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_rouge, examples = evaluate(model, loaders["test"], device, scorer, args.max_decode_length)
    result = {"model": args.model, "best_epoch": best_epoch,
              "best_dev_rouge_l": best_score, "test_rouge_l": test_rouge,
              "checkpoint": str(best_path)}
    (output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {best_path} (epoch {best_epoch}, dev ROUGE-L={best_score:.4f})")
    print(f"Test ROUGE-L: {test_rouge:.4f}")
    for i, (ref, hypo, score) in enumerate(examples, 1):
        print(f"\nExample {i} | ROUGE-L={score:.4f}\nREF:  {ref}\nHYP:  {hypo}")


if __name__ == "__main__":
    main()
