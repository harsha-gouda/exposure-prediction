"""
Heterogeneous GAT link prediction model for exposure prediction.

Wraps HeteroGATEncoder + FoodOriginPredictionHead (renamed as ExposurePredictionHead)
for link prediction between compound and metadata_value nodes.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn, Tensor
from torch_geometric.data import HeteroData

from .configs import ModelConfig
from .encoders import HeteroGATEncoder
from .decoders import FoodOriginPredictionHead

# Supervised edge type for this workflow
SUPERVISED_EDGE_TYPE = ("compound", "observed_in", "metadata_value")


class HeteroLinkPredModel(nn.Module):
    def __init__(
        self,
        data_metadata: Tuple[List[str], List[Tuple[str, str, str]]],
        cfg: ModelConfig,
        supervised_edge_types: List[Tuple[str, str, str]],
        data: HeteroData = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.supervised_edge_types = supervised_edge_types

        # Compute edge attribute dimensions from graph data
        edge_dims = {}
        if data is not None:
            for edge_type in data.edge_types:
                if hasattr(data[edge_type], "edge_attr") and data[edge_type].edge_attr is not None:
                    edge_dims[edge_type] = data[edge_type].edge_attr.size(-1)
                else:
                    edge_dims[edge_type] = 0

        num_nodes_by_type = {}
        if data is not None:
            for node_type in data.node_types:
                num_nodes_by_type[node_type] = data[node_type].num_nodes

        self.encoder = HeteroGATEncoder(
            data_metadata, cfg, num_nodes_by_type, edge_dims=edge_dims if data is not None else None
        )

        # Link prediction decoder for compound ↔ metadata_value edges
        self.decoders = nn.ModuleDict()
        for edge_type in supervised_edge_types:
            self.decoders[str(edge_type)] = FoodOriginPredictionHead(
                embedding_dim=cfg.hidden_dim,
                hidden_dim=cfg.hidden_dim,
                dropout=cfg.dropout,
            )

    def init_node_features(self, data: HeteroData, device: torch.device) -> Dict[str, Tensor]:
        """Delegate to encoder which handles compound (fp) vs embedding node types."""
        return self.encoder.init_node_features(data, device)

    def predict_edge_scores(
        self,
        z_dict: Dict[str, Tensor],
        edge_type: Tuple[str, str, str],
        edge_label_index: Tensor,
    ) -> Tensor:
        src_type, _, dst_type = edge_type
        decoder = self.decoders[str(edge_type)]
        return decoder(z_dict[src_type], z_dict[dst_type], edge_label_index)

    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        edge_attr_dict: Dict[Tuple[str, str, str], Tensor] = None,
    ) -> Dict[str, Tensor]:
        return self.encoder(x_dict, edge_index_dict, edge_attr_dict)
