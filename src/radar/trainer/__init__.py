"""Training PII-RADAR with Hugging Face's Trainer.

``factory.get_trainer`` builds the trainer a run's config names: ``radar`` and
``profile_conditioned_radar`` are the PII-RADAR trainers, ``sampling`` their
length-balanced sampler, ``reporting`` what they log, ``callbacks`` and
``replacement_callbacks`` the callbacks they run, the latter the in-loop
detection validation that selects the checkpoint.
"""

from .factory import get_trainer

__all__ = ["get_trainer"]
