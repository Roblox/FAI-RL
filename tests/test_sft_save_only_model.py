import logging
from types import SimpleNamespace

import pytest

from core.config import DataConfig, TrainingConfig
from trainers import cpt_trainer, sft_trainer, sft_vlm_trainer

TRAINERS = [
    (sft_trainer, "SFTTrainer"),
    (sft_vlm_trainer, "SFTVLMTrainer"),
    (cpt_trainer, "CPTTrainer"),
]


def _trainer(module, cls_name, **training):
    trainer = object.__new__(getattr(module, cls_name))
    trainer.logger = logging.getLogger(f"test_{cls_name}")
    trainer._split_mode = False
    trainer.config = SimpleNamespace(
        model=SimpleNamespace(trust_remote_code=False),
        training=TrainingConfig(
            output_dir="out",
            per_device_train_batch_size=8,
            gradient_accumulation_steps=1,
            bf16=False,
            fp16=False,
            **training,
        ),
        data=DataConfig(),
        wandb=SimpleNamespace(enabled=False),
    )
    return trainer


@pytest.mark.parametrize("module,cls_name", TRAINERS)
@pytest.mark.parametrize("save_only_model", [True, False])
def test_forwards_save_only_model_to_trl_config(module, cls_name, save_only_model):
    # TRL defaults to False, which saves optimizer state in every checkpoint:
    # several times the model's size for a full fine-tune.
    args = _trainer(module, cls_name, save_only_model=save_only_model).setup_training_args()

    assert args.save_only_model is save_only_model
