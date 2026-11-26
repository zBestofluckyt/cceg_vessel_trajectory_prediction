"""Six-variate AIS adapter for the pinned iTransformer implementation."""

from types import SimpleNamespace

from torch import nn

from .itransformer_reference.reference import Model


class ITransformerTrajectory(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = Model(
            SimpleNamespace(
                seq_len=30,
                pred_len=30,
                d_model=256,
                n_heads=8,
                e_layers=2,
                d_ff=1024,
                dropout=0.1,
                use_norm=False,
                output_attention=False,
                embed="timeF",
                freq="s",
                class_strategy="projection",
                factor=1,
                activation="gelu",
            )
        )

    def encode(self, history):
        tokens, _ = self.core.encoder(
            self.core.enc_embedding(history, None), attn_mask=None
        )
        return tokens

    def project(self, tokens):
        return self.core.projector(tokens).permute(0, 2, 1)[..., :2]

    def forward(self, history):
        return self.project(self.encode(history))
