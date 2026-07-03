from collections import deque

import numpy as np
import torch
from torch import nn


class _DensityLSTM(nn.Module):
    def __init__(self, hidden_size: int = 24) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class CrowdLSTMPredictor:
    """Online LSTM predictor for near-future zone density."""

    def __init__(
        self,
        sequence_len: int = 20,
        hidden_size: int = 24,
        lr: float = 1e-3,
        train_interval: int = 20,
        train_epochs: int = 1,
        history_limit: int = 4000,
        device: str | None = None,
    ) -> None:
        self.sequence_len = sequence_len
        self.train_interval = train_interval
        self.train_epochs = train_epochs
        self.history: deque[float] = deque(maxlen=history_limit)
        self.steps = 0
        self.trained = False

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _DensityLSTM(hidden_size=hidden_size).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def update(self, value: float) -> None:
        self.history.append(max(0.0, float(value)))
        self.steps += 1

    def train_if_ready(self) -> None:
        if self.steps % self.train_interval != 0:
            return

        batch = self._build_batch()
        if batch is None:
            return

        x, y = batch
        self.model.train()

        for _ in range(self.train_epochs):
            pred = self.model(x)
            loss = self.criterion(pred, y)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.trained = True

    def predict(self, horizon: int = 30) -> list[float]:
        if horizon <= 0:
            return []

        if len(self.history) < self.sequence_len:
            baseline = float(np.mean(self.history)) if self.history else 0.0
            return [baseline for _ in range(horizon)]

        if not self.trained:
            baseline = float(self.history[-1])
            return [baseline for _ in range(horizon)]

        recent = np.array(list(self.history)[-self.sequence_len :], dtype=np.float32)
        scale = max(float(recent.max()), 1.0)
        seq = (recent / scale).reshape(1, self.sequence_len, 1)
        seq_t = torch.tensor(seq, dtype=torch.float32, device=self.device)

        forecasts: list[float] = []
        self.model.eval()
        with torch.no_grad():
            for _ in range(horizon):
                pred_norm = float(self.model(seq_t).item())
                pred_norm = max(0.0, pred_norm)
                pred = pred_norm * scale
                forecasts.append(pred)

                next_seq = seq_t.clone()
                next_seq[:, :-1, :] = seq_t[:, 1:, :]
                next_seq[:, -1, 0] = pred_norm
                seq_t = next_seq

        return forecasts

    def _build_batch(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if len(self.history) <= self.sequence_len:
            return None

        series = np.array(self.history, dtype=np.float32)
        series = series[-min(len(series), 350) :]
        scale = max(float(series.max()), 1.0)
        scaled = series / scale

        x_batch = []
        y_batch = []
        for idx in range(len(scaled) - self.sequence_len):
            x_batch.append(scaled[idx : idx + self.sequence_len])
            y_batch.append(scaled[idx + self.sequence_len])

        if not x_batch:
            return None

        x = torch.tensor(np.array(x_batch), dtype=torch.float32, device=self.device).unsqueeze(-1)
        y = torch.tensor(np.array(y_batch), dtype=torch.float32, device=self.device).unsqueeze(-1)
        return x, y
