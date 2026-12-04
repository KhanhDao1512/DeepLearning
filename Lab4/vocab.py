"""Tokenization and vocabularies for the PhoMT translation assignment."""
from __future__ import annotations

import json
import re
from pathlib import Path


class Vocab:
    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

    def __init__(self, data_path: str | Path, src_language: str = "english", tgt_language: str = "vietnamese"):
        self.src_language, self.tgt_language = src_language, tgt_language
        self.specials = [self.PAD, self.BOS, self.EOS, self.UNK]
        self.pad_idx, self.bos_idx, self.eos_idx, self.unk_idx = range(4)
        files = [Path(data_path)] if Path(data_path).is_file() else sorted(Path(data_path).glob("*.json"))
        if not files:
            raise FileNotFoundError(f"Không tìm thấy file JSON dữ liệu trong: {data_path}")
        src_words, tgt_words = set(), set()
        for file in files:
            rows = json.loads(file.read_text(encoding="utf-8"))
            for row in rows:
                src_words.update(self.tokenize(row[src_language]))
                tgt_words.update(self.tokenize(row[tgt_language]))
        self.src_itos = self.specials + sorted(src_words)
        self.tgt_itos = self.specials + sorted(tgt_words)
        self.src_stoi = {word: i for i, word in enumerate(self.src_itos)}
        self.tgt_stoi = {word: i for i, word in enumerate(self.tgt_itos)}

    @staticmethod
    def tokenize(sentence: str) -> list[str]:
        sentence = sentence.lower().strip()
        sentence = re.sub(r"([!?.,:;\"'()\[\]/$&*%\-])", r" \1 ", sentence)
        return sentence.split()

    @property
    def total_src_tokens(self) -> int:
        return len(self.src_itos)

    @property
    def total_tgt_tokens(self) -> int:
        return len(self.tgt_itos)

    def encode_sentence(self, sentence: str, language: str):
        import torch
        src = language == self.src_language
        stoi = self.src_stoi if src else self.tgt_stoi
        tokens = [self.BOS] + self.tokenize(sentence) + [self.EOS]
        return torch.tensor([stoi.get(token, self.unk_idx) for token in tokens], dtype=torch.long)

    def decode_sentence(self, tensor, language: str) -> list[str]:
        itos = self.src_itos if language == self.src_language else self.tgt_itos
        sentences = []
        for row in tensor.detach().cpu().tolist():
            words = []
            for idx in row:
                if idx == self.eos_idx:
                    break
                if idx not in (self.pad_idx, self.bos_idx):
                    words.append(itos[idx] if 0 <= idx < len(itos) else self.UNK)
            sentences.append(" ".join(words))
        return sentences
