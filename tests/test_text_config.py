import json
from pathlib import Path

import pytest

from src.edit_regen.text_config import (
    TextDataArguments,
    TextModelArguments,
    TextTrainingArguments,
    args_from_config,
    infer_model_max_length,
    parse_args,
    save_args,
)


def test_args_from_config_and_cli_precedence(tmp_path):
    model, data, training = args_from_config("regen_naive", "regen_qwen3_0.6B")
    assert model.model_name_or_path == "Qwen/Qwen3-0.6B"
    assert model.attn_implementation == "sdpa"
    assert data.tasks == "privasis_english_templates_on_the_fly"
    assert training.learning_rate == pytest.approx(1e-4)
    assert training.warmup_steps == pytest.approx(0.03)
    assert training.trainer_class == "ReGenTrainer"

    _, data, training = parse_args(
        [
            "--method",
            "regen_naive",
            "--config",
            "regen_qwen3_0.6B",
            "--output_dir",
            str(tmp_path),
            "--learning_rate",
            "0.5",
            "--num_samples",
            "512",
            "--report_to",
            "none",
        ],
        save_config=False,
    )
    assert training.learning_rate == pytest.approx(0.5)
    assert data.num_samples == 512
    assert training.output_dir == str(tmp_path)


def test_validation_and_saved_config(tmp_path):
    model = TextModelArguments(model_name_or_path="model", llm_name="smol")
    data = TextDataArguments(tasks="task")
    training = TextTrainingArguments(output_dir=str(tmp_path), report_to="none")
    output = save_args(model, data, training)
    payload = json.loads(output.read_text())
    assert payload["model_args"]["llm_name"] == "smol"
    assert payload["training_args"]["output_dir"] == str(tmp_path)

    training.lambda_copy = -1
    with pytest.raises(ValueError, match="lambda_copy"):
        training.validate_regen_loss_weights()


def test_infer_model_max_length():
    class Config:
        max_position_embeddings = 8192

    class Model:
        config = Config()

    class Tokenizer:
        model_max_length = 4096

    assert infer_model_max_length(Model(), Tokenizer(), 6000) == 4096
    assert infer_model_max_length(Model(), Tokenizer(), 2048) == 2048
