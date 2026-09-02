sbatch --gres=gpu:4 --job-name=regen-fixed-noise-init --output=logs/job-%j.out bash_scripts/sprint_run.bash \
    bash_scripts/regen/train.bash \
    preset=profile_conditioned_regen \
    model.architecture.initialization_ckpt_path=/storage1/antoni/regen_train/outputs/profile_reconstruction/modernbert_pretrained_qwen_bidi_lora_fixed_noise_10ep/model.pth \
    experiment_name=profile_conditioned_regen_fixed_noise_init