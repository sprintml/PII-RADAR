"""Variational profile encoder and frozen one-pass decoder composition."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.utils import ModelOutput

from src.edit_regen.config import (
    DecoderLoRAConfig,
    ProfileEncoderConfig,
    ProfileProjectorConfig,
    ProfileQFormerConfig,
    ProfileVAEConfig,
)

from .profile_encoder import GaussianProfileLatent, GaussianProfilePosterior
from .profile_encoder_decoder import (
    ProfileDecodeOutput,
    ProfileEncoderDecoder,
    _pack_labels,
    _valid_attention_mask,
)


@dataclass
class VariationalProfileEncoderDecoderOutput(ModelOutput):
    """Dense reconstruction output and VAE reporting diagnostics."""

    loss: Tensor | None = None
    logits: Tensor | None = None
    reconstruction_loss: Tensor | None = None
    reconstruction_token_nll: Tensor | None = None
    kl_loss: Tensor | None = None
    negative_elbo: Tensor | None = None
    kl_beta: Tensor | None = None
    posterior_standard_deviation: Tensor | None = None
    posterior_mean: Tensor | None = None
    posterior_log_variance: Tensor | None = None


class VariationalProfileEncoderDecoder(ProfileEncoderDecoder):
    """Reconstruct profiles through a learned diagonal-Gaussian latent."""

    variational_enabled = True

    def __init__(
        self,
        decoder: nn.Module,
        encoder_config: ProfileEncoderConfig,
        projector_config: ProfileProjectorConfig,
        vae_config: ProfileVAEConfig,
        *,
        encoder_model: nn.Module | None = None,
        qformer_config: ProfileQFormerConfig | None = None,
        decoder_lora_config: DecoderLoRAConfig | None = None,
        base_model_name_or_path: str | None = None,
        qwen_revision: str | None = None,
        qwen_source_sha256: str | None = None,
        tokenizer_fingerprint: str | None = None,
        encoder_tokenizer_fingerprint: str | None = None,
        profile_serialization: str,
        initialization_ancestry: dict[str, object] | None = None,
    ) -> None:
        if not isinstance(vae_config, ProfileVAEConfig):
            raise TypeError("vae_config must be a ProfileVAEConfig")
        vae_config.validate()
        super().__init__(
            decoder=decoder,
            encoder_config=encoder_config,
            projector_config=projector_config,
            encoder_model=encoder_model,
            qformer_config=qformer_config,
            decoder_lora_config=decoder_lora_config,
            base_model_name_or_path=base_model_name_or_path,
            qwen_revision=qwen_revision,
            qwen_source_sha256=qwen_source_sha256,
            tokenizer_fingerprint=tokenizer_fingerprint,
            encoder_tokenizer_fingerprint=encoder_tokenizer_fingerprint,
            profile_serialization=profile_serialization,
            initialization_ancestry=initialization_ancestry,
        )
        self.vae_config = vae_config
        self.posterior = GaussianProfileLatent(
            self.encoder.output_dim,
            vae_config,
        )
        ignored_at_inference = set(
            getattr(self.config, "keys_to_ignore_at_inference", ()) or ()
        )
        ignored_at_inference.update(
            {
                "reconstruction_loss",
                "reconstruction_token_nll",
                "kl_loss",
                "negative_elbo",
                "kl_beta",
                "posterior_standard_deviation",
                "posterior_mean",
                "posterior_log_variance",
            }
        )
        self.config.keys_to_ignore_at_inference = sorted(ignored_at_inference)

    def encode_posterior(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        sample: bool | None = None,
        epsilon: Tensor | None = None,
    ) -> GaussianProfilePosterior:
        """Encode a profile and return its posterior and selected latent."""
        if sample is None:
            sample = self.training
        encoded = self.encode(input_ids, attention_mask)
        return self.posterior(encoded, sample=sample, epsilon=epsilon)

    def decode_prior(
        self,
        latent: Tensor,
        output_lengths: Tensor | Sequence[int],
    ) -> ProfileDecodeOutput:
        """Decode states supplied directly in the standard-normal latent space."""
        return self.decode(self.project(latent), output_lengths)

    @staticmethod
    def _reconstruction_token_nll(
        logits: Tensor,
        packed_labels: Tensor,
    ) -> Tensor:
        """Return per-token negative log likelihood, zero where ignored."""
        if logits.ndim != 3 or packed_labels.ndim != 2:
            raise ValueError("logits and packed_labels have invalid ranks")
        if logits.shape[:2] != packed_labels.shape:
            raise ValueError("logits and packed_labels must align by batch and token")
        supervised = packed_labels.ne(-100)
        if not supervised.any(dim=1).all():
            raise ValueError("each profile must contain at least one supervised label")
        safe_labels = packed_labels.masked_fill(~supervised, 0)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            token_nll = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                safe_labels.reshape(-1),
                reduction="none",
            ).reshape_as(safe_labels)
            token_nll = token_nll * supervised.to(dtype=torch.float32)
        return token_nll

    @classmethod
    def _reconstruction_nll(
        cls,
        logits: Tensor,
        packed_labels: Tensor,
    ) -> Tensor:
        """Return token-summed negative log likelihood for each profile."""
        return cls._reconstruction_token_nll(logits, packed_labels).sum(dim=1)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        encoder_input_ids: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        num_items_in_batch: Tensor | None = None,
        sample_latent: bool | None = None,
        epsilon: Tensor | None = None,
        kl_beta: float = 1.0,
        **kwargs,
    ) -> VariationalProfileEncoderDecoderOutput:
        """Encode, select a posterior state, decode, and optionally compute ELBO."""
        del num_items_in_batch
        kwargs.pop("return_dict", None)
        requested_cache = kwargs.pop("use_cache", False)
        if requested_cache:
            raise ValueError(
                "VariationalProfileEncoderDecoder does not support cached decoding"
            )
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(
                "Unexpected VariationalProfileEncoderDecoder arguments: "
                f"{unknown}"
            )
        if not math.isfinite(float(kl_beta)) or float(kl_beta) < 0.0:
            raise ValueError("kl_beta must be finite and non-negative")

        valid_mask = _valid_attention_mask(input_ids, attention_mask)
        if not valid_mask.any(dim=1).all():
            raise ValueError("each profile must contain at least one valid token")
        lengths = valid_mask.sum(dim=1)
        if encoder_input_ids is None:
            encoder_input_ids = input_ids
        if encoder_attention_mask is None:
            encoder_attention_mask = (
                valid_mask
                if encoder_input_ids.shape == input_ids.shape
                else torch.ones_like(encoder_input_ids, dtype=torch.bool)
            )
        posterior = self.encode_posterior(
            encoder_input_ids,
            encoder_attention_mask,
            sample=sample_latent,
            epsilon=epsilon,
        )
        decoded = self.decode(self.project(posterior.latent), lengths)

        beta = torch.tensor(
            float(kl_beta),
            device=posterior.mean.device,
            dtype=torch.float32,
        )
        kl_loss = posterior.kl_per_profile.mean()
        reconstruction_loss = None
        reconstruction_token_nll = None
        negative_elbo = None
        loss = None
        if labels is not None:
            if labels.ndim != 2 or labels.shape != input_ids.shape:
                raise ValueError(
                    "labels must be shaped [batch, sequence] matching input_ids"
                )
            packed_labels = _pack_labels(
                labels,
                valid_mask,
                decoded.target_logits.shape[1],
            )
            reconstruction_token_nll = self._reconstruction_token_nll(
                decoded.target_logits,
                packed_labels,
            )
            reconstruction_per_profile = reconstruction_token_nll.sum(dim=1)
            reconstruction_loss = reconstruction_per_profile.mean()
            # Reporting splits the reconstruction term by target token, so the
            # detached per-token view travels with the outputs.
            reconstruction_token_nll = reconstruction_token_nll.detach()
            negative_elbo = (
                reconstruction_per_profile + posterior.kl_per_profile
            ).mean()
            loss = (
                reconstruction_per_profile
                + beta * posterior.kl_per_profile
            ).mean()

        return VariationalProfileEncoderDecoderOutput(
            loss=loss,
            logits=decoded.logits,
            reconstruction_loss=reconstruction_loss,
            reconstruction_token_nll=reconstruction_token_nll,
            kl_loss=kl_loss,
            negative_elbo=negative_elbo,
            kl_beta=beta,
            posterior_standard_deviation=posterior.standard_deviation.mean(),
            posterior_mean=posterior.mean,
            posterior_log_variance=posterior.log_variance,
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return strict identity metadata for a variational adapter."""
        metadata = super().checkpoint_metadata()
        metadata.update(
            {
                "checkpoint_type": "variational_profile_encoder_decoder_adapter",
                "format_version": 2,
                "posterior_topology": {
                    "input_dim": self.posterior.input_dim,
                    "slots": self.output_slots,
                    "intermediate_dim": self.vae_config.intermediate_dim,
                    "output_dim": self.posterior.output_dim,
                    "activation": "SiLU",
                    "mean_parameterization": "residual_delta",
                    "scale_parameterization": "clamped_log_variance",
                    "log_variance_init": self.vae_config.log_variance_init,
                    "min_log_variance": self.vae_config.min_log_variance,
                    "max_log_variance": self.vae_config.max_log_variance,
                    "prior": "standard_normal",
                },
            }
        )
        return metadata


__all__ = [
    "VariationalProfileEncoderDecoder",
    "VariationalProfileEncoderDecoderOutput",
]
