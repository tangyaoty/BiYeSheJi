import os
import sys
sys.path.insert(0, os.getcwd())
from drl_env import ALNSEnv

env = ALNSEnv(mode='test', iters_per_horizon=10, horizon_len=10800.0)
obs, info = env.reset(seed=0, options={'scene_name':'场景1'})
print('reset info', info)
action = 0
done = False
while not done:
    obs, rew, done, term, info = env.step(action)
    print('step done', done, 'reward', rew)
print('info keys', list(info.keys()))
print('final_profit', info.get('final_profit'), 'committed_profit', info.get('committed_profit'))
print('committed_solution total:', env.committed_solution.total_profit)
