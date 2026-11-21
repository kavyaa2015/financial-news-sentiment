"""PyTorch recurrent sentiment classifier architectures."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RNNClassifier(nn.Module):
    """Bidirectional recurrent classifier for three sentiment classes."""

    def __init__(
        self,
        vocab_size: int,
        cell_type: str,
        embed_dim: int = 128,
        hidden: int = 128,
        dropout: float = 0.4,
    ) -> None:
        """Initialize embedding and a bidirectional recurrent layer."""
        super().__init__()
        if cell_type not in {"rnn", "lstm", "gru"}:
            raise ValueError("cell_type must be 'rnn', 'lstm', or 'gru'")

        self.cell_type = cell_type
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout)

        recurrent_class = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }[cell_type]
        self.recurrent = recurrent_class(
            embed_dim,
            hidden,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden * 2, 3)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Encode padded sequences and produce logits for three classes."""
        embedded = self.embedding_dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, hidden = self.recurrent(packed)
        if self.cell_type == "lstm":
            hidden = hidden[0]

        final_state = torch.cat((hidden[0], hidden[1]), dim=1)
        return self.classifier(self.output_dropout(final_state))
