# Copyright (c) 2018-2022, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import ctypes
import os
import signal
import socket
import subprocess
import sys
import time

from utils.config import set_np_formatting, set_seed, get_args, parse_sim_params, load_cfg
from utils.parse_task import parse_task

from rl_games.algos_torch import players
from rl_games.algos_torch import torch_ext
from rl_games.common import env_configurations, experiment, vecenv
from rl_games.common.algo_observer import AlgoObserver
from rl_games.torch_runner import Runner

import numpy as np
import copy
import torch

from learning import amp_agent
from learning import amp_players
from learning import amp_models
from learning import amp_network_builder

from learning import ase_agent
from learning import ase_players
from learning import ase_models
from learning import ase_network_builder

from learning import hrl_agent
from learning import hrl_players
from learning import hrl_models
from learning import hrl_network_builder

from learning import case_hrl_agent
from learning import case_hrl_players

args = None
cfg = None
cfg_train = None

def create_rlgpu_env(**kwargs):
    use_horovod = cfg_train['params']['config'].get('multi_gpu', False) and not args.multi_gpu
    if use_horovod:
        import horovod.torch as hvd

        rank = hvd.rank()
        print("Horovod rank: ", rank)

        cfg_train['params']['seed'] = cfg_train['params']['seed'] + rank

        args.device = 'cuda'
        args.device_id = rank
        args.rl_device = 'cuda:' + str(rank)

        cfg['rank'] = rank
        cfg['rl_device'] = 'cuda:' + str(rank)

    sim_params = parse_sim_params(args, cfg, cfg_train)
    task, env = parse_task(args, cfg, cfg_train, sim_params)

    print('num_envs: {:d}'.format(env.num_envs))
    print('num_actions: {:d}'.format(env.num_actions))
    print('num_obs: {:d}'.format(env.num_obs))
    print('num_states: {:d}'.format(env.num_states))
    
    frames = kwargs.pop('frames', 1)
    if frames > 1:
        env = wrappers.FrameStack(env, frames, False)
    return env


class RLGPUAlgoObserver(AlgoObserver):
    def __init__(self, use_successes=True):
        self.use_successes = use_successes
        return

    def after_init(self, algo):
        self.algo = algo
        self.consecutive_successes = torch_ext.AverageMeter(1, self.algo.games_to_track).to(self.algo.ppo_device)
        self.writer = self.algo.writer
        return

    def process_infos(self, infos, done_indices):
        if isinstance(infos, dict):
            if (self.use_successes == False) and 'consecutive_successes' in infos:
                cons_successes = infos['consecutive_successes'].clone()
                self.consecutive_successes.update(cons_successes.to(self.algo.ppo_device))
            if self.use_successes and 'successes' in infos:
                successes = infos['successes'].clone()
                self.consecutive_successes.update(successes[done_indices].to(self.algo.ppo_device))
        return

    def after_clear_stats(self):
        self.mean_scores.clear()
        return

    def after_print_stats(self, frame, epoch_num, total_time):
        if self.consecutive_successes.current_size > 0:
            mean_con_successes = self.consecutive_successes.get_mean()
            self.writer.add_scalar('successes/consecutive_successes/mean', mean_con_successes, frame)
            self.writer.add_scalar('successes/consecutive_successes/iter', mean_con_successes, epoch_num)
            self.writer.add_scalar('successes/consecutive_successes/time', mean_con_successes, total_time)
        return


class RLGPUEnv(vecenv.IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        self.env = env_configurations.configurations[config_name]['env_creator'](**kwargs)
        self.use_global_obs = (self.env.num_states > 0)

        self.full_state = {}
        self.full_state["obs"] = self.reset()
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()
        return

    def step(self, action):
        next_obs, reward, is_done, info = self.env.step(action)

        # todo: improve, return only dictinary
        self.full_state["obs"] = next_obs
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()
            return self.full_state, reward, is_done, info
        else:
            return self.full_state["obs"], reward, is_done, info

    def reset(self, env_ids=None):
        self.full_state["obs"] = self.env.reset(env_ids)
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()
            return self.full_state
        else:
            return self.full_state["obs"]

    def get_number_of_agents(self):
        return self.env.get_number_of_agents()

    def get_env_info(self):
        info = {}
        info['action_space'] = self.env.action_space
        info['observation_space'] = self.env.observation_space
        info['amp_observation_space'] = self.env.amp_observation_space

        if self.use_global_obs:
            info['state_space'] = self.env.state_space
            print(info['action_space'], info['observation_space'], info['state_space'])
        else:
            print(info['action_space'], info['observation_space'])

        return info


vecenv.register('RLGPU', lambda config_name, num_actors, **kwargs: RLGPUEnv(config_name, num_actors, **kwargs))
env_configurations.register('rlgpu', {
    'env_creator': lambda **kwargs: create_rlgpu_env(**kwargs),
    'vecenv_type': 'RLGPU'})

def build_alg_runner(algo_observer):
    runner = Runner(algo_observer)
    runner.algo_factory.register_builder('amp', lambda **kwargs : amp_agent.AMPAgent(**kwargs))
    runner.player_factory.register_builder('amp', lambda **kwargs : amp_players.AMPPlayerContinuous(**kwargs))
    runner.model_builder.model_factory.register_builder('amp', lambda network, **kwargs : amp_models.ModelAMPContinuous(network))  
    runner.model_builder.network_factory.register_builder('amp', lambda **kwargs : amp_network_builder.AMPBuilder())
    
    runner.algo_factory.register_builder('ase', lambda **kwargs : ase_agent.ASEAgent(**kwargs))
    runner.player_factory.register_builder('ase', lambda **kwargs : ase_players.ASEPlayer(**kwargs))
    runner.model_builder.model_factory.register_builder('ase', lambda network, **kwargs : ase_models.ModelASEContinuous(network))  
    runner.model_builder.network_factory.register_builder('ase', lambda **kwargs : ase_network_builder.ASEBuilder())

    # C-ASE: Same as ASE but with additional features (FSS, EFM, SRF)
    runner.algo_factory.register_builder('case', lambda **kwargs : ase_agent.ASEAgent(**kwargs))
    runner.player_factory.register_builder('case', lambda **kwargs : ase_players.ASEPlayer(**kwargs))
    runner.model_builder.model_factory.register_builder('case', lambda network, **kwargs : ase_models.ModelASEContinuous(network))  
    runner.model_builder.network_factory.register_builder('case', lambda **kwargs : ase_network_builder.ASEBuilder())
    
    runner.algo_factory.register_builder('hrl', lambda **kwargs : hrl_agent.HRLAgent(**kwargs))
    runner.player_factory.register_builder('hrl', lambda **kwargs : hrl_players.HRLPlayer(**kwargs))
    runner.model_builder.model_factory.register_builder('hrl', lambda network, **kwargs : hrl_models.ModelHRLContinuous(network))
    runner.model_builder.network_factory.register_builder('hrl', lambda **kwargs : hrl_network_builder.HRLBuilder())

    # C-ASE HRL: hybrid discrete-continuous action space (skill_label + latent_z)
    runner.algo_factory.register_builder('case_hrl', lambda **kwargs : case_hrl_agent.CASEHRLAgent(**kwargs))
    runner.player_factory.register_builder('case_hrl', lambda **kwargs : case_hrl_players.CASEHRLPlayer(**kwargs))
    runner.model_builder.model_factory.register_builder('case_hrl', lambda network, **kwargs : hrl_models.ModelHRLContinuous(network))
    runner.model_builder.network_factory.register_builder('case_hrl', lambda **kwargs : hrl_network_builder.HRLBuilder())

    return runner

def launch_ranks():
    # --multi_gpu: runs this command once per visible GPU, each process (rank) seeing its GPU alone, until all have ended;
    # a rank that fails, or a signal to this process, ends all of them
    devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = devices.split(',') if devices else [str(i) for i in range(torch.cuda.device_count())]
    if not devices:
        raise RuntimeError('--multi_gpu: no visible GPU')

    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    libc = ctypes.CDLL('libc.so.6')

    procs = []
    for rank, device in enumerate(devices):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, RANK=str(rank), WORLD_SIZE=str(len(devices)),
                   MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port), PYTHONUNBUFFERED='1')
        # only rank 0 prints; PR_SET_PDEATHSIG ends a rank whose launcher is gone
        procs.append(subprocess.Popen([sys.executable] + sys.argv, env=env, stdout=None if rank == 0 else subprocess.DEVNULL,
                                      preexec_fn=lambda: libc.prctl(1, signal.SIGTERM)))

    def stop(signum, frame):
        sys.exit(128 + signum)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    try:
        while True:
            codes = [proc.poll() for proc in procs]
            if any(codes) or None not in codes:
                code = next((c for c in codes if c), 0)
                break
            time.sleep(1)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

    return 128 - code if code < 0 else code

def main():
    global args
    global cfg
    global cfg_train

    set_np_formatting()
    args = get_args()
    cfg, cfg_train, logdir = load_cfg(args)

    seed = cfg_train['params'].get("seed", -1)
    if args.multi_gpu:
        if args.horovod or not args.train or cfg_train['params']['algo']['name'] not in ('ase', 'case'):
            raise ValueError('--multi_gpu supports training the low-level controller only (algo case or ase), without --horovod')
        if 'RANK' not in os.environ:
            sys.exit(launch_ranks())

        # each rank has its own seed
        if seed != -1:
            seed += int(os.environ['RANK'])
        cfg_train['params']['config']['multi_gpu'] = True
        cfg_train['params']['config']['multi_gpu_backend'] = 'torch'

    cfg_train['params']['seed'] = set_seed(seed, cfg_train['params'].get("torch_deterministic", False))

    if args.horovod:
        cfg_train['params']['config']['multi_gpu'] = args.horovod

    if args.horizon_length != -1:
        cfg_train['params']['config']['horizon_length'] = args.horizon_length

    if args.minibatch_size != -1:
        cfg_train['params']['config']['minibatch_size'] = args.minibatch_size

    if args.amp_minibatch_size != -1:
        cfg_train['params']['config']['amp_minibatch_size'] = args.amp_minibatch_size
        
    if args.motion_file:
        cfg['env']['motion_file'] = args.motion_file

    cfg_train['params']['network']['label_length'] = args.labellength
    cfg_train['params']['config']['label_length'] = args.labellength
    cfg_train['params']['config']['save_frequency'] = args.save_frequency

    # Frank
    cfg_train['params']['network']['if_dropout'] = args.if_dropout
    cfg_train['params']['network']['dropout_rate'] = args.dropout_rate


    cfg_train['params']['network']['obs_steps'] = args.numAMPObsSteps
    cfg_train['params']['config']['obs_steps'] = args.numAMPObsSteps
    cfg_train['params']['network']['nlabels'] = args.nlabels

    cfg_train['params']['network']['skill_latent_size'] = args.skill_latent_size
    cfg_train['params']['config']['style_latent_size'] = args.style_latent_size



    cfg_train['params']['config']['start_focal_epoch'] = args.start_focal_epoch
    cfg_train['params']['config']['if_focal'] = args.if_focal
    cfg_train['params']['config']['nlabels'] = args.nlabels




    cfg['env']['numAMPObsSteps'] = args.numAMPObsSteps
    cfg['env']['test'] = args.test
    cfg['env']['alpha'] = args.alpha
    cfg['env']['experiment'] = args.experiment

    # Skeletal Residual Forces (SRF)
    if args.enable_srf:
        cfg['env']['enableSRF'] = True
        cfg['env']['srfScale'] = args.srf_scale
        cfg['env']['srfRewardWeight'] = args.srf_reward_weight

    # Create default directories for weights and statistics
    cfg_train['params']['config']['style_latent_size'] = args.style_latent_size
    cfg_train['params']['config']['disc_reward_w'] = args.w_disc
    cfg_train['params']['config']['enc_reward_w'] = args.w_latent

    # Skill label update during testing
    cfg_train['params']['config']['if_update_skill_label'] = args.if_update_skill_label
    cfg_train['params']['config']['skill_label_step'] = args.skill_label_step
    cfg_train['params']['config']['clip2group_mapping'] = args.clip2group_mapping
    cfg_train['params']['config']['fss_alpha'] = args.alpha
    cfg_train['params']['config']['user_control'] = args.user_control

    # LLC-specific parameters for HRL training
    cfg_train['params']['config']['llc_nlabels'] = args.llc_nlabels
    cfg_train['params']['config']['llc_skill_latent_size'] = args.llc_skill_latent_size
    cfg_train['params']['config']['llc_style_latent_size'] = args.llc_style_latent_size
    cfg_train['params']['config']['llc_numAMPObsSteps'] = args.llc_numAMPObsSteps
    cfg_train['params']['config']['llc_if_dropout'] = args.llc_if_dropout
    cfg_train['params']['config']['llc_dropout_rate'] = args.llc_dropout_rate
    cfg_train['params']['config']['llc_enable_srf'] = args.llc_enable_srf
    cfg_train['params']['config']['llc_srf_scale'] = args.llc_srf_scale
    cfg_train['params']['config']['llc_labellength'] = args.llc_labellength

    # If LLC uses SRF, environment also needs SRF enabled to handle LLC's 76-dim output
    if args.llc_enable_srf:
        cfg['env']['enableSRF'] = True
        cfg['env']['srfScale'] = args.llc_srf_scale
        cfg['env']['srfBodies'] = [
            "pelvis", "torso", "head", "right_upper_arm", "right_lower_arm", "right_hand",
            "left_upper_arm", "left_lower_arm", "left_hand", "right_thigh", "right_shin",
            "right_foot", "left_thigh", "left_shin", "left_foot"
        ]

    vargs = vars(args)

    algo_observer = RLGPUAlgoObserver()

    runner = build_alg_runner(algo_observer)
    runner.load(cfg_train)
    runner.reset()
    runner.run(vargs)

    if args.multi_gpu:
        # the ranks leave together, after rank 0 has written the last checkpoint
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()

    return

if __name__ == '__main__':
    main()
