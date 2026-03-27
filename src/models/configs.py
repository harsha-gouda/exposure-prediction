from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    embedding_dim: int = 256
    hidden_dim: int = 256
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.1
    fp_dim: int = 2048  # Morgan fingerprint input dimension for compound nodes


@dataclass
class PretrainConfig:
    embedding_dim: int = 256
    hidden_dim: int = 256
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.1
    temperature: float = 0.2
    fp_dim: int = 2048
