"""Small 1D-CNN over a 10 s window of raw-ish channels (about 27k parameters).

Three convolution layers slide along time (kernel 5 = 0.5 s), then average- and max-pooling
over the window feed one linear layer. Channel normalization (train-set mean / std) is stored
inside the model as buffers, so a saved model carries its own preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

TRAIN_THREADS = 4  # leave the rest of the 6-core box for its other jobs
MIN_STD = 1e-3
KERNEL = 5
WIDTHS = (32, 48, 64)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    batch_size: int = 512
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 3  # stop after this many epochs without a better validation macro-F1
    seed: int = 0


class WindowCNN(nn.Module):
    def __init__(self, n_channels: int, n_classes: int, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.maximum(std, MIN_STD), dtype=torch.float32))
        layers: list[nn.Module] = []
        width_in = n_channels
        for i, width in enumerate(WIDTHS):
            stride = 1 if i == 0 else 2
            layers += [
                nn.Conv1d(width_in, width, KERNEL, stride=stride, padding=KERNEL // 2),
                nn.BatchNorm1d(width),
                nn.ReLU(),
            ]
            width_in = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(2 * WIDTHS[-1], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, time, channels] -> logits [batch, classes]."""
        h = self.features(((x - self.mean) / self.std).transpose(1, 2))
        return self.head(torch.cat((h.mean(dim=-1), h.amax(dim=-1)), dim=1))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(train_windows: np.ndarray, n_classes: int, seed: int = 0) -> WindowCNN:
    """A freshly initialised model; `seed` fixes the initial weights."""
    torch.manual_seed(seed)
    flat = train_windows.reshape(-1, train_windows.shape[-1])
    return WindowCNN(train_windows.shape[-1], n_classes, flat.mean(axis=0), flat.std(axis=0))


def predict_proba(model: WindowCNN, windows: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(windows[start : start + batch_size]))
            out.append(torch.softmax(model(batch), dim=1).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.head.out_features), np.float32)


def train(
    model: WindowCNN,
    train_data: tuple[np.ndarray, np.ndarray],
    val_data: tuple[np.ndarray, np.ndarray],
    config: TrainConfig,
    score,
    log=print,
) -> tuple[WindowCNN, list[dict]]:
    """Class-weighted cross-entropy with AdamW; keeps the epoch with the best `score(val)`."""
    torch.manual_seed(config.seed)
    torch.set_num_threads(TRAIN_THREADS)
    x_train, y_train = train_data
    counts = np.bincount(y_train, minlength=model.head.out_features).astype(np.float64)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    rng = np.random.default_rng(config.seed)
    best, best_state, history, stale = -1.0, None, [], 0
    for epoch in range(config.epochs):
        loss = _epoch(model, x_train, y_train, loss_fn, optimizer, config.batch_size, rng)
        val_score = float(score(val_data[1], predict_proba(model, val_data[0]).argmax(axis=1)))
        history.append({"epoch": epoch + 1, "train_loss": loss, "val_macro_f1": val_score})
        log(f"epoch {epoch + 1}: loss {loss:.4f}  val macro-F1 {val_score:.4f}")
        if val_score > best:
            best, stale = val_score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def _epoch(model, x, y, loss_fn, optimizer, batch_size: int, rng: np.random.Generator) -> float:
    model.train()
    order = rng.permutation(len(x))
    total, seen = 0.0, 0
    for start in range(0, len(order), batch_size):
        idx = np.sort(order[start : start + batch_size])
        xb = torch.from_numpy(np.ascontiguousarray(x[idx]))
        yb = torch.from_numpy(y[idx].astype(np.int64))
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += float(loss) * len(idx)
        seen += len(idx)
    return total / max(seen, 1)
