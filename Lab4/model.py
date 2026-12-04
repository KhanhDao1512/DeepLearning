"""Three-layer LSTM encoder-decoder with optional Bahdanau or Luong attention."""
import torch
from torch import nn


class Seq2seqLSTM(nn.Module):
    def __init__(self, d_model: int, n_encoder: int, n_decoder: int, dropout: float, vocab, attention: str = "bahdanau"):
        super().__init__()
        if n_encoder != n_decoder:
            raise ValueError("This implementation expects equal encoder and decoder layer counts")
        if attention not in ("none", "bahdanau", "luong"):
            raise ValueError("attention must be one of: none, bahdanau, luong")
        self.vocab, self.n_encoder, self.n_decoder = vocab, n_encoder, n_decoder
        self.d_model, self.hidden = d_model, 2 * d_model
        self.attention = attention
        self.src_embedding = nn.Embedding(vocab.total_src_tokens, d_model, padding_idx=vocab.pad_idx)
        self.encoder = nn.LSTM(d_model, d_model, num_layers=n_encoder, batch_first=True,
                               dropout=dropout if n_encoder > 1 else 0.0, bidirectional=True)
        self.tgt_embedding = nn.Embedding(vocab.total_tgt_tokens, self.hidden, padding_idx=vocab.pad_idx)
        if attention == "bahdanau":
            self.attn_key = nn.Linear(self.hidden, self.hidden, bias=False)
            self.attn_query = nn.Linear(self.hidden, self.hidden, bias=False)
            self.attn_energy = nn.Linear(self.hidden, 1, bias=False)
        elif attention == "luong":
            self.attn_query = nn.Linear(self.hidden, self.hidden, bias=False)  # Luong general score
        decoder_input = self.hidden * (2 if attention != "none" else 1)
        self.decoder = nn.LSTM(decoder_input, self.hidden, num_layers=n_decoder, batch_first=True,
                               dropout=dropout if n_decoder > 1 else 0.0)
        self.output_projection = nn.Linear(self.hidden * 2, self.hidden) if attention != "none" else nn.Identity()
        self.output_head = nn.Linear(self.hidden, vocab.total_tgt_tokens)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, src):
        enc, (h, c) = self.encoder(self.src_embedding(src))
        # Each bidirectional layer's final forward/backward states initialize its decoder layer.
        h = h.view(self.n_encoder, 2, src.size(0), self.d_model).permute(0, 2, 1, 3).reshape(self.n_decoder, src.size(0), self.hidden).contiguous()
        c = c.view(self.n_encoder, 2, src.size(0), self.d_model).permute(0, 2, 1, 3).reshape(self.n_decoder, src.size(0), self.hidden).contiguous()
        mask = src.ne(self.vocab.pad_idx)
        return enc, (h, c), mask

    def attend(self, query, enc, mask):
        if self.attention == "bahdanau":
            energy = self.attn_energy(torch.tanh(self.attn_key(enc) + self.attn_query(query).unsqueeze(1))).squeeze(-1)
        else:
            energy = torch.bmm(self.attn_query(query).unsqueeze(1), enc.transpose(1, 2)).squeeze(1)
        energy = energy.masked_fill(~mask, torch.finfo(energy.dtype).min)
        weights = torch.softmax(energy, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc).squeeze(1)
        return context

    def decode_step(self, token, state, enc, mask):
        embedded = self.tgt_embedding(token)
        if self.attention != "none":
            context = self.attend(state[0][-1], enc, mask)
            decoder_input = torch.cat([embedded, context], dim=-1)
        else:
            decoder_input = embedded
        out, state = self.decoder(decoder_input.unsqueeze(1), state)
        if self.attention != "none":
            out = torch.tanh(self.output_projection(torch.cat([out.squeeze(1), context], dim=-1)))
        else:
            out = out.squeeze(1)
        return self.output_head(out), state

    def forward(self, src, target):
        enc, state, mask = self.encode(src)
        # Without attention, teacher forcing is a single batched LSTM call.
        # This avoids one CUDA kernel launch per target token.
        if self.attention == "none":
            embedded = self.tgt_embedding(target[:, :-1])
            decoded, _ = self.decoder(embedded, state)
            logits = self.output_head(decoded)
            return self.loss_fn(logits.reshape(-1, logits.size(-1)), target[:, 1:].reshape(-1))

        logits = []
        # Inputs are BOS..last-token; targets to predict are next-token..EOS.
        for t in range(target.size(1) - 1):
            step_logits, state = self.decode_step(target[:, t], state, enc, mask)
            logits.append(step_logits)
        logits = torch.stack(logits, dim=1)
        return self.loss_fn(logits.reshape(-1, logits.size(-1)), target[:, 1:].reshape(-1))

    @torch.no_grad()
    def predict(self, src, max_length: int = 100):
        enc, state, mask = self.encode(src)
        token = torch.full((src.size(0),), self.vocab.bos_idx, dtype=torch.long, device=src.device)
        finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        outputs = []
        for _ in range(max_length):
            logits, state = self.decode_step(token, state, enc, mask)
            token = logits.argmax(-1)
            token = torch.where(finished, torch.full_like(token, self.vocab.pad_idx), token)
            outputs.append(token)
            finished |= token.eq(self.vocab.eos_idx)
            if finished.all():
                break
        return torch.stack(outputs, dim=1) if outputs else torch.empty((src.size(0), 0), dtype=torch.long, device=src.device)
