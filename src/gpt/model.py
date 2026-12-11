"""Architettura GPT: self-attention causale, multi-head, feed-forward, blocco Transformer e modello."""

from typing import override

import torch
from torch import nn
from torch.nn import functional as F

from gpt.config import GPTConfig


class Head(nn.Module):
    """Una testa di self-attention causale con scaling (scaled dot-product)."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float) -> None:
        super().__init__()
        # Proiezioni senza bias per Query, Key e Value
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Maschera triangolare: non è un parametro da addestrare, ma segue il modello su GPU
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        _, T, _ = x.shape
        k = self.key(x)  # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        # Affinità scalata per sqrt(head_size): evita che la softmax saturi
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        # Maschera causale: il token t non vede i token futuri
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, hs)
        return wei @ v  # (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Più teste in parallelo, concatenate e riproiettate alla dimensione C."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList(
            [Head(cfg.n_embd, head_size, cfg.block_size, cfg.dropout) for _ in range(cfg.n_head)]
        )
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, C)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Rete per token: il calcolo che segue la comunicazione dell'attention."""

    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # espansione 4x
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),  # compressione
            nn.Dropout(dropout),
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Blocco Transformer pre-LayerNorm con connessioni residue."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.sa = MultiHeadAttention(cfg)
        self.ffwd = FeedForward(cfg.n_embd, cfg.dropout)
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))  # comunicazione tra token
        x = x + self.ffwd(self.ln2(x))  # calcolo dentro ogni token
        return x


class GPT(nn.Module):
    """Decoder Transformer a livello di carattere."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)  # LayerNorm finale prima dell'LM head
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)

    @override
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # idx: (B, T) interi; targets: (B, T) interi oppure None
        _, T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = self.blocks(tok_emb + pos_emb)  # (B, T, C)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, V)

        loss: torch.Tensor | None = None
        if targets is not None:
            # cross_entropy vuole (N, V) e (N,): srotoliamo il batch
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Campiona max_new_tokens caratteri a partire dal contesto idx (B, T)."""
        for _ in range(max_new_tokens):
            # La tabella delle posizioni ha block_size righe: teniamo solo l'ultima finestra
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)  # solo l'ultima posizione
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
