"""PhoMT JSON dataset and batching."""
import json
from pathlib import Path

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class PhoMTDataset(Dataset):
    def __init__(self, path: str | Path, vocab):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.vocab = vocab
        for i, item in enumerate(self.data):
            if "english" not in item or "vietnamese" not in item:
                raise ValueError(f"Mẫu {i} trong {self.path} thiếu trường english/vietnamese")
        # Tokenize once; __getitem__ is called again on every epoch.
        self.encoded = [
            (vocab.encode_sentence(item["english"], "english"),
             vocab.encode_sentence(item["vietnamese"], "vietnamese"))
            for item in self.data
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        english, vietnamese = self.encoded[index]
        return {
            "english": english,
            "vietnamese": vietnamese,
        }


def collate_fn(items: list[dict]) -> dict:
    return {
        "english": pad_sequence([x["english"] for x in items], batch_first=True, padding_value=0),
        "vietnamese": pad_sequence([x["vietnamese"] for x in items], batch_first=True, padding_value=0),
    }
