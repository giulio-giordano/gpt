"""Addestramento: stima della loss, ottimizzazione AdamW, salvataggio e caricamento del checkpoint."""

from dataclasses import asdict, replace
from pathlib import Path

import torch

from gpt.config import GPTConfig, TrainConfig
from gpt.data import CharTokenizer, download_tinyshakespeare, get_batch, split_train_val
from gpt.model import GPT


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    tcfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Media della loss su più batch, con dropout spento."""
    model.eval()
    out: dict[str, float] = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(tcfg.eval_iters)
        for k in range(tcfg.eval_iters):
            xb, yb = get_batch(data, model.cfg.block_size, tcfg.batch_size, device)
            _, loss = model(xb, yb)
            assert loss is not None  # con targets la loss è sempre calcolata
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(model: GPT, tokenizer: CharTokenizer, path: Path) -> None:
    """Salva pesi, configurazione e vocabolario: basta questo per riusare il modello."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(model.cfg),
            "chars": tokenizer.chars,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[GPT, CharTokenizer]:
    """Ricostruisce modello e tokenizer da un checkpoint salvato con save_checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, CharTokenizer(ckpt["chars"])


def train(gcfg: GPTConfig, tcfg: TrainConfig) -> tuple[GPT, CharTokenizer]:
    """Addestra il GPT su Tiny Shakespeare e salva il checkpoint."""
    torch.manual_seed(tcfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Dati: testo -> interi -> tensore -> split train/val
    text = download_tinyshakespeare(tcfg.data_url, Path(tcfg.data_path))
    tokenizer = CharTokenizer.from_text(text)
    gcfg = replace(gcfg, vocab_size=tokenizer.vocab_size)  # il vocabolario dipende dai dati
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = split_train_val(data, tcfg.train_ratio)

    # Modello e ottimizzatore
    model = GPT(gcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parametri: {n_params / 1e6:.2f} M")
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.learning_rate)

    for it in range(tcfg.max_iters):
        # Ogni tanto stampiamo la loss di train e validazione
        if it % tcfg.eval_interval == 0 or it == tcfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, tcfg, device)
            print(f"step {it:5d}: train {losses['train']:.4f}, val {losses['val']:.4f}")

        # Un passo di addestramento: forward, azzeramento gradienti, backward, aggiornamento
        xb, yb = get_batch(train_data, gcfg.block_size, tcfg.batch_size, device)
        _, loss = model(xb, yb)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    save_checkpoint(model, tokenizer, Path(tcfg.checkpoint_path))
    print(f"Checkpoint salvato in {tcfg.checkpoint_path}")
    return model, tokenizer


@torch.no_grad()
def generate_text(
    model: GPT,
    tokenizer: CharTokenizer,
    n_chars: int,
    device: torch.device,
    prompt: str = "\n",
) -> str:
    """Genera testo in stile Shakespeare a partire da un prompt (default: a capo)."""
    model.eval()
    ctx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    return tokenizer.decode(model.generate(ctx, n_chars)[0].tolist())


if __name__ == "__main__":
    train(GPTConfig(), TrainConfig())
