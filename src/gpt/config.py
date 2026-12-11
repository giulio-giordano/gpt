"""Iperparametri del modello GPT e dell'addestramento."""

from dataclasses import dataclass

# URL ufficiale del dataset Tiny Shakespeare (~1 MB di testo, usato da Karpathy)
TINYSHAKESPEARE_URL: str = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


@dataclass(frozen=True, slots=True)
class GPTConfig:
    """Architettura del modello."""

    vocab_size: int = 65  # numero di caratteri distinti; viene aggiornato dal tokenizer
    block_size: int = 256  # T: lunghezza massima del contesto
    n_embd: int = 384  # C: dimensione dei vettori di ogni token
    n_head: int = 6  # teste di attention per blocco
    n_layer: int = 6  # blocchi Transformer in sequenza
    dropout: float = 0.2  # probabilità di azzeramento


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Parametri dell'addestramento."""

    batch_size: int = 64  # B: sequenze elaborate in parallelo
    max_iters: int = 5000  # passi di ottimizzazione totali
    eval_interval: int = 500  # ogni quanti passi stampare la loss
    eval_iters: int = 200  # batch usati per stimare la loss
    learning_rate: float = 3e-4  # lr di AdamW
    train_ratio: float = 0.9  # quota del testo usata per il training
    seed: int = 1337  # rende riproducibili i batch casuali
    data_url: str = TINYSHAKESPEARE_URL
    data_path: str = "data/input.txt"
    checkpoint_path: str = "checkpoints/gpt.pt"
