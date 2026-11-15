import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

from rl_games.algos_torch.running_mean_std import RunningMeanStd


class TorchWrapper:
    '''
    torch.distributed in place of Horovod: one process (rank) per GPU, each seeing its GPU alone.
    The ranks hold the same parameters, normalizers and optimizer state at all times.
    '''
    def __init__(self):
        self.rank = int(os.environ['RANK'])
        self.rank_size = int(os.environ['WORLD_SIZE'])
        dist.init_process_group('nccl')
        print('Starting torch.distributed with rank: {0}, size: {1}'.format(self.rank, self.rank_size))

    def update_algo_config(self, config):
        if self.rank != 0:
            config['print_stats'] = False
        return config

    def setup_algo(self, algo):
        if algo.mixed_precision or algo.has_central_value:
            raise NotImplementedError('multi_gpu: mixed_precision and central_value_config are not supported')

        # every rank starts from rank 0's parameters and statistics
        for tensor in self._state(algo):
            dist.broadcast(tensor, 0)

        algo.optimizer = SynchronizedOptimizer(algo.optimizer, self.rank_size)
        for normalizer in self._normalizers(algo):
            normalizer.gather_moments = self._gather_moments

    def sync_stats(self, algo):
        frames = torch.tensor(algo.curr_frames, device='cuda')
        dist.all_reduce(frames)
        algo.curr_frames = frames.item()

        # bit sums of what the ranks must share
        sums = torch.stack([t.reshape(-1).view(torch.int32 if t.element_size() == 4 else torch.int64).sum() for t in self._state(algo)])
        low, high = sums.clone(), sums.clone()
        dist.all_reduce(low, dist.ReduceOp.MIN)
        dist.all_reduce(high, dist.ReduceOp.MAX)
        if not torch.equal(low, high):
            raise RuntimeError('multi_gpu: the ranks differ in parameters or statistics after epoch {0}'.format(algo.epoch_num))

    def broadcast_value(self, val, name):
        buf = val.cuda()
        dist.broadcast(buf, 0)
        val.copy_(buf)

    def average_value(self, val, name):
        avg_tensor = val.clone()
        dist.all_reduce(avg_tensor)
        return avg_tensor / self.rank_size

    def _normalizers(self, algo):
        modules = [v for v in vars(algo).values() if isinstance(v, torch.nn.Module)]
        return [m for module in modules for m in module.modules() if isinstance(m, RunningMeanStd)]

    def _state(self, algo):
        state = list(algo.model.state_dict().values())
        for normalizer in self._normalizers(algo):
            state += list(normalizer.buffers())
        if hasattr(algo, 'sampling_weight_buffer'):
            state.append(algo.sampling_weight_buffer)
        return state

    def _gather_moments(self, mean, var):
        moments = torch.stack([mean, var])
        all_moments = [torch.empty_like(moments) for _ in range(self.rank_size)]
        dist.all_gather(all_moments, moments)
        return all_moments


class SynchronizedOptimizer:
    '''
    averages the gradients over the ranks before each step (the interface of Horovod's DistributedOptimizer)
    '''
    def __init__(self, optimizer, rank_size):
        self._optimizer = optimizer
        self._rank_size = rank_size
        self._skip = False

    def __getattr__(self, name):
        return getattr(self._optimizer, name)

    def synchronize(self):
        grads = [p.grad for group in self._optimizer.param_groups for p in group['params'] if p.grad is not None]
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat)
        flat /= self._rank_size
        offset = 0
        for g in grads:
            g.copy_(flat[offset:offset + g.numel()].view_as(g))
            offset += g.numel()

    @contextmanager
    def skip_synchronize(self):
        self._skip = True
        try:
            yield
        finally:
            self._skip = False

    def step(self, *args, **kwargs):
        if not self._skip:
            self.synchronize()
        return self._optimizer.step(*args, **kwargs)
