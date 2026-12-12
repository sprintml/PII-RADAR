"""Small PII-RADAR models and batches shared by the model, trainer and runtime tests.

Nothing here is a test. `TinyRadarModel` borrows the production objective
methods onto a toy backbone; the `*_model` builders make real, tiny Qwen3 PII-RADAR
decoders with their heads attached.
"""

from types import SimpleNamespace

import torch

from src.radar.config import DecoderLoRAConfig, TrainableComponentsConfig
from src.radar.models.radar import (
    NonConditionedQwen3RadarLM,
    Qwen3RadarLM,
    TextProfileConditionedQwen3RadarLM,
)
from tests.support.qwen import tiny_qwen_config

LORAS_HEADS = ("loras", "copy_gate", "frame_expand")
FULL_DECODER_HEADS = ("full_decoder", "copy_gate", "frame_expand")

# The tiny vocabulary's EOS stand-in; PAD is 0 and the copy token is 31.
SEPARATOR = 1
COPY_TOKEN = 31


class TinyRadarModel(torch.nn.Module):
    """Small differentiable backbone with the same frozen/trainable boundary.

    It borrows the production objective methods verbatim, so tests exercise the
    shipped code rather than a copy of it, without paying for a real 152k-row
    vocabulary projection.
    """

    copy_token_id = 10

    forward = Qwen3RadarLM.forward
    scored_mask = Qwen3RadarLM.scored_mask
    replacement_loss = Qwen3RadarLM.replacement_loss
    generate = Qwen3RadarLM.generate
    expand_frames = Qwen3RadarLM.expand_frames
    objective = Qwen3RadarLM.objective
    decode_frames = Qwen3RadarLM.decode_frames
    span_bounds = Qwen3RadarLM.span_bounds
    _attach_frame_expansion = Qwen3RadarLM._attach_frame_expansion

    def __init__(self, upsample_factor=2, slot_token_id=0, replacement_objective="ctc"):
        super().__init__()
        self.embedding = torch.nn.Embedding(11, 6)
        self.backbone = torch.nn.Linear(6, 6, bias=False)
        self.lora_A = torch.nn.Parameter(torch.randn(2, 6) * 0.1)
        self.lora_B = torch.nn.Parameter(torch.randn(6, 2) * 0.1)
        self.copy_gate = torch.nn.Linear(6, 1)
        self.unembedding = torch.nn.Linear(6, 11, bias=False)
        self.requires_grad_(False)
        self.lora_A.requires_grad_(True)
        self.lora_B.requires_grad_(True)
        self.copy_gate.requires_grad_(True)
        self.seen_backbone_inputs = []
        # Attached last, as in the real model: frame_expand is a trained head,
        # so it stays outside the frozen set.
        self._attach_frame_expansion(upsample_factor, slot_token_id, replacement_objective)

    def get_output_embeddings(self):
        return self.unembedding

    def forward_backbone(self, input_ids=None, attention_mask=None, **kwargs):
        del kwargs
        ids = input_ids
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask
        self.seen_backbone_inputs.append((ids.detach().clone(), mask.detach().clone()))
        hidden = self.embedding(ids)
        context = (hidden * mask.unsqueeze(-1)).sum(1, keepdim=True)
        context = context / mask.sum(1, keepdim=True).unsqueeze(-1)
        hidden = hidden + context
        return torch.tanh(self.backbone(hidden) + hidden @ self.lora_A.T @ self.lora_B.T)


def tiny_batch():
    """Three rows for `TinyRadarModel`: one edited, one untouched, one edited and padded."""
    return {
        "input_ids": torch.tensor([[0, 0, 1, 2, 3], [1, 2, 3, 4, 5], [0, 0, 7, 8, 9]]),
        "attention_mask": torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]),
        "labels": torch.tensor(
            [
                [-100, -100, 10, 2, 10],
                [10, 10, 10, 10, 10],
                [-100, -100, 7, 8, 10],
            ]
        ),
        # A one-token span holding a two-token target, and a two-token span
        # holding a repeated-token target that needs all four positions.
        "edit_spans": [
            [{"source_start": 1, "source_end": 2, "target_ids": [4, 5]}],
            [],
            [{"source_start": 0, "source_end": 2, "target_ids": [6, 6, 5]}],
        ],
    }


def without_edits(batch):
    """The same batch with every label a copy and no span: nothing to replace."""
    return {
        **batch,
        "labels": torch.where(batch["attention_mask"].bool(), 10, -100),
        "edit_spans": [[] for _ in batch["edit_spans"]],
    }


def model_inputs(batch):
    """Only the tensors a forward pass or `generate` reads, with no supervision."""
    return {key: batch[key] for key in ("input_ids", "attention_mask")}


def _with_heads(model, components, lora_rank, **attach):
    model.attach_radar_heads(
        decoder_lora_config=None if lora_rank is None else DecoderLoRAConfig(rank=lora_rank),
        trainable_config=TrainableComponentsConfig(components=components),
        base_model_name_or_path="tiny-qwen",
        qwen_revision=None,
        tokenizer_fingerprint="f" * 64,
        slot_token_id=0,
        **attach,
    )
    model.copy_token_id = COPY_TOKEN
    model.finalize_trainability()
    return model


def non_conditioned_model(components=LORAS_HEADS, lora_rank=2):
    """A tiny non-conditioned PII-RADAR model: the decoder reads the document alone."""
    return _with_heads(NonConditionedQwen3RadarLM(tiny_qwen_config()), components, lora_rank)


def text_profile_model(components=LORAS_HEADS, separator=SEPARATOR, lora_rank=2, **setting):
    """A tiny text-conditioned PII-RADAR model; `setting` is `attention_mode`, `replacement_objective`, ..."""
    return _with_heads(
        TextProfileConditionedQwen3RadarLM(tiny_qwen_config()),
        components,
        lora_rank,
        profile_separator_id=separator,
        **setting,
    )


def document_batch():
    """One left-padded document for the non-conditioned model."""
    return {
        "input_ids": torch.tensor([[0, 2, 3, 4]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1]]),
        "labels": torch.tensor([[-100, COPY_TOKEN, 3, COPY_TOKEN]]),
        "edit_spans": [[{"source_start": 1, "source_end": 2, "target_ids": [5, 6]}]],
    }


def text_batch():
    """Two left-padded rows of ``[profile, EOS, document, EOS]``.

    Row 0: profile ``[4, 5]``, document ``[2, 3, 6]``; row 1: profile ``[6]``,
    document ``[3, 2]``. Labels ignore the profile; labels, spans and positions
    are in document coordinates.
    """
    return {
        "input_ids": torch.tensor([[4, 5, 1, 2, 3, 6, 1], [0, 0, 6, 1, 3, 2, 1]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]]),
        "labels": torch.tensor(
            [
                [-100, -100, -100, 31, 3, 31, 31],
                [-100, -100, -100, -100, 3, 31, 31],
            ]
        ),
        "edit_spans": [
            [{"source_start": 1, "source_end": 2, "target_ids": [5, 6], "pii_type": "name"}],
            [{"source_start": 0, "source_end": 1, "target_ids": [4], "pii_type": "email"}],
        ],
    }


# The document columns of `text_batch`: everything after each row's profile.
TEXT_DOCUMENT = [[False] * 3 + [True] * 4, [False] * 4 + [True] * 3]


def constant_collator(batch):
    """A collator that always returns `batch`, with a tokenizer that prints ids."""

    def collator(items):
        assert len(items) == len(batch["edit_spans"])
        return batch

    collator.tokenizer = SimpleNamespace(decode=lambda ids: " ".join(map(str, ids)))
    return collator
