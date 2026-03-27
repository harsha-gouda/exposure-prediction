"""
Heterogeneous GAT encoder for the exposure prediction GNN.

Key difference from foodprediction/encoders.py:
  - 'compound' nodes: initialized from pre-computed 2048-bit Morgan fingerprints
    via a linear projection (not a learnable embedding lookup).
  - 'metadata_value' nodes: learnable embeddings (same as before).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv

from .configs import ModelConfig, PretrainConfig

# Node type that carries pre-computed fingerprint features
COMPOUND_NODE_TYPE = "compound"


class HeteroGATEncoder(nn.Module):
    def __init__(
        self,
        metadata: Tuple[List[str], List[Tuple[str, str, str]]],
        cfg: ModelConfig | PretrainConfig,
        num_nodes_by_type: Dict[str, int],
        edge_dims: Dict[Tuple[str, str, str], int] = None,
    ):
        super().__init__()
        node_types, edge_types = metadata
        self.node_types = node_types
        self.edge_types = edge_types
        self.cfg = cfg

        # Compound nodes: project from fp_dim → embedding_dim
        self.compound_proj = nn.Linear(cfg.fp_dim, cfg.embedding_dim)

        # All other node types: learnable embeddings
        self.embeddings = nn.ModuleDict({
            node_type: nn.Embedding(
                num_embeddings=num_nodes_by_type[node_type],
                embedding_dim=cfg.embedding_dim,
            )
            for node_type in node_types
            if node_type != COMPOUND_NODE_TYPE
        })

        self.layers = nn.ModuleList()
        in_dim = cfg.embedding_dim
        for _ in range(cfg.num_layers):
            conv = HeteroConv(
                {
                    edge_type: GATConv(
                        in_channels=(in_dim, in_dim),
                        out_channels=cfg.hidden_dim // cfg.num_heads,
                        heads=cfg.num_heads,
                        dropout=cfg.dropout,
                        add_self_loops=False,
                        concat=True,
                        edge_dim=edge_dims.get(edge_type, 0) if edge_dims else 0,
                    )
                    for edge_type in edge_types
                },
                aggr="sum",
            )
            self.layers.append(conv)
            in_dim = cfg.hidden_dim

        self.dropout = nn.Dropout(cfg.dropout)

    def init_node_features(self, data, device: torch.device) -> Dict[str, Tensor]:
        """
        Initialise node feature tensors.

        Compound nodes: project the pre-computed Morgan fingerprint matrix stored
        in data['compound'].x.

        All other node types: look up learnable embeddings by node index.
        """
        x_dict: Dict[str, Tensor] = {}
        for node_type in self.node_types:
            if node_type == COMPOUND_NODE_TYPE:
                fp = data[node_type].x.to(device)       # [N, fp_dim]
                x_dict[node_type] = self.compound_proj(fp)  # [N, embedding_dim]
            else:
                num_nodes = data[node_type].num_nodes
                idx = torch.arange(num_nodes, device=device)
                x_dict[node_type] = self.embeddings[node_type](idx)
        return x_dict

    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        edge_attr_dict: Dict[Tuple[str, str, str], Tensor] = None,
    ) -> Dict[str, Tensor]:
        h_dict = x_dict
        for conv in self.layers:
            h_dict = conv(h_dict, edge_index_dict, edge_attr_dict)
            h_dict = {k: F.elu(self.dropout(v)) for k, v in h_dict.items()}
        return h_dict
