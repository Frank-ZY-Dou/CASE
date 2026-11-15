#!/bin/bash
# Train C·ASE low-level controller with 87 skills on four GPUs (--multi_gpu: one process and simulation per GPU)
# Arguments are per GPU. An epoch holds 4 times the samples of train_87.sh, so the epoch counts are divided by 4,
# and so are the minibatch sizes: an update uses as many samples as in train_87.sh

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib


CUDA_VISIBLE_DEVICES=0,1,2,3 python case/run.py --task HumanoidAMPGetup --cfg_env case/data/cfg/humanoid_ase_sword_shield_getup.yaml \
--cfg_train case/data/cfg/train/rlg/case_humanoid.yaml \
--motion_file case/data/motions/reallusion_sword_shield/dataset_reallusion_sword_shield_avg.yaml \
--clip2group_mapping case/data/motions/reallusion_sword_shield/motion_to_group_mapping.yaml \
--labellength 1 --num_envs 2048 --numAMPObsSteps 20 --nlabels 87 --skill_latent_size 64 --style_latent_size 16 \
--experiment case_87skills_multi_gpu \
--if_focal --start_focal_epoch 625 \
--dropout_rate 0.1 --if_dropout \
--headless --alpha 0.1 --save_frequency 125 \
--multi_gpu --minibatch_size 4096 --amp_minibatch_size 1024
