cd /home/c02anko/CISPA-az6/dp_ft_dm-2024/regen_train
ngpus=`nvidia-smi --query-gpu=name --format=csv,noheader | wc -l`

export WANDB_PROJECT=edit_regen
torchrun --standalone --nproc_per_node=$ngpus --module src.edit_regen.finetune \
	stack=profile_encoding \
	recipe.per_device_train_batch_size=32 \
	recipe.learning_rate=0.001 \
	experiment_name=profiles_full_long_bigger \
	recipe.global_train_batch_size=1024 \
	recipe.num_train_epochs=5 \
	recipe.warmup_steps=0.0 \
	profile_encoder=big \
	profile_encoder.depth=12 \
	profile_encoder.hidden_dim=1024
