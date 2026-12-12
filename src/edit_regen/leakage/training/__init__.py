"""OLMo2 / Gemma3 fine-tuning of the leakage target and reference models.

Modules:
    text_config  argument dataclasses and the config/leakage/models YAML registry
                 (``args_from_config``, ``parse_args``)
    models       ``load_model_and_tokenizer``, ``load_pretrained_weights``
    callbacks    ``FullModelEpochCheckpointCallback`` (epoch_<k> checkpoints)
    factory      ``get_trainer``, ``infer_model_max_length``
    finetune     the training entrypoint (``python -m ...training.finetune``)
"""
