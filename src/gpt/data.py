"""Dati: download di Tiny Shakespeare, tokenizzazione a caratteri e generazione dei batch."""

import urllib.request
from pathlib import Path

import torch

# Un batch è la coppia (input x, target y), entrambe di forma (B, T)
type Batch = tuple[torch.Tensor, torch.Tensor]


class CharTokenizer:
    """Associa a ogni carattere distinto un intero e viceversa."""

    def __init__(self, chars: list[str]) -> None:
        self.chars: list[str] = chars  # l'ordine definisce gli interi
        self.vocab_size: int = len(chars)
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(chars)}  # carattere -> intero
        self.itos: dict[int, str] = {i: ch for i, ch in enumerate(chars)}  # intero -> carattere

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Costruisce il vocabolario con tutti i caratteri distinti del testo."""
        return cls(sorted(set(text)))

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def download_tinyshakespeare(url: str, path: Path) -> str:
    """Scarica il dataset se non è già presente in locale e lo restituisce come stringa."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path.read_text(encoding="utf-8")


def split_train_val(data: torch.Tensor, train_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Divide la sequenza di token in train e validazione (es. 90% / 10%)."""
    n = int(train_ratio * len(data))
    return data[:n], data[n:]


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> Batch:
    """Estrae B sequenze casuali di lunghezza T; y è x spostato di una posizione."""
    # Posizioni di partenza casuali, una per ogni esempio del batch
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
