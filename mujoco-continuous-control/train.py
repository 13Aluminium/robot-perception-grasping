import argparse, os, random
from dataclasses import dataclass
import numpy as np, torch, torch.nn as nn, torch.optim as optim, yaml
from collections import deque
from envs.mujoco_wrapper import MujocoEnvWrapper
from utils.logging_utils import get_logger
from utils.seed_utils import set_seed

class ReplayBuffer:
    def __init__(self, capacity:int=100000):
        self.capacity=capacity; self.buffer=deque(maxlen=capacity)
    def add(self, *transition): self.buffer.append(transition)
    def sample(self, batch_size:int):
        idx=np.random.choice(len(self.buffer), batch_size, replace=False)
        batch=[self.buffer[i] for i in idx]
        return map(np.array, zip(*batch))
    def __len__(self): return len(self.buffer)

class ActorCritic(nn.Module):
    def __init__(self, obs_dim:int, act_dim:int, hidden:int=256):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, act_dim))
        self.critic=nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden,1))
        self.log_std=nn.Parameter(torch.zeros(act_dim))
    def forward(self, x):
        mean=self.actor(x); std=torch.exp(self.log_std)
        return mean, std, self.critic(x)

@dataclass
class Config:
    env_id:str
    seed:int=42
    total_steps:int=10000
    gamma:float=0.99
    lam:float=0.95
    lr:float=3e-4
    rollout_steps:int=1024
    ppo_epochs:int=5
    minibatch_size:int=128
    clip_ratio:float=0.2
    reward_scale:float=1.0
    hidden_size:int=256

class PPOTrainer:
    def __init__(self, cfg:Config):
        self.cfg=cfg
        self.logger=get_logger('train')
        self.env=MujocoEnvWrapper(cfg.env_id, reward_scale=cfg.reward_scale)
        obs_dim=self.env.observation_space.shape[0]
        act_dim=self.env.action_space.shape[0]
        self.model=ActorCritic(obs_dim, act_dim, cfg.hidden_size)
        self.optim=optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.replay=ReplayBuffer()

    def _gae(self, rewards, values, dones, last_value):
        adv=np.zeros_like(rewards, dtype=np.float32); gae=0.0
        for t in reversed(range(len(rewards))):
            next_value=last_value if t==len(rewards)-1 else values[t+1]
            delta=rewards[t]+self.cfg.gamma*next_value*(1-dones[t])-values[t]
            gae=delta+self.cfg.gamma*self.cfg.lam*(1-dones[t])*gae
            adv[t]=gae
        returns=adv+values
        return adv, returns

    def train(self):
        obs,_=self.env.reset(); total=0
        os.makedirs('checkpoints', exist_ok=True)
        while total < self.cfg.total_steps:
            obs_buf=[]; act_buf=[]; logp_buf=[]; rew_buf=[]; done_buf=[]; val_buf=[]
            for _ in range(self.cfg.rollout_steps):
                obs_t=torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                mean,std,val=self.model(obs_t)
                dist=torch.distributions.Normal(mean,std)
                act=dist.sample(); logp=dist.log_prob(act).sum(-1)
                next_obs,rew,term,trunc,info=self.env.step(act.squeeze(0).detach().numpy())
                done=term or trunc
                obs_buf.append(obs); act_buf.append(act.squeeze(0).detach().numpy()); logp_buf.append(logp.item())
                rew_buf.append(rew); done_buf.append(float(done)); val_buf.append(val.item())
                self.replay.add(obs, act.squeeze(0).detach().numpy(), rew, next_obs, done)
                obs = next_obs if not done else self.env.reset()[0]
                total += 1
                if total >= self.cfg.total_steps: break
            with torch.no_grad():
                last_value=self.model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))[2].item()
            adv, ret=self._gae(np.array(rew_buf), np.array(val_buf), np.array(done_buf), last_value)
            adv=(adv-adv.mean())/(adv.std()+1e-8)
            obs_t=torch.tensor(np.array(obs_buf), dtype=torch.float32)
            act_t=torch.tensor(np.array(act_buf), dtype=torch.float32)
            old_logp_t=torch.tensor(np.array(logp_buf), dtype=torch.float32)
            adv_t=torch.tensor(adv, dtype=torch.float32)
            ret_t=torch.tensor(ret, dtype=torch.float32)
            for _ in range(self.cfg.ppo_epochs):
                idx=np.random.permutation(len(obs_buf))
                for start in range(0, len(idx), self.cfg.minibatch_size):
                    mb=idx[start:start+self.cfg.minibatch_size]
                    mean,std,val=self.model(obs_t[mb])
                    dist=torch.distributions.Normal(mean,std)
                    logp=dist.log_prob(act_t[mb]).sum(-1)
                    ratio=(logp-old_logp_t[mb]).exp()
                    s1=ratio*adv_t[mb]; s2=torch.clamp(ratio,1-self.cfg.clip_ratio,1+self.cfg.clip_ratio)*adv_t[mb]
                    actor_loss=-torch.min(s1,s2).mean()
                    critic_loss=((val.squeeze(-1)-ret_t[mb])**2).mean()
                    loss=actor_loss+0.5*critic_loss
                    self.optim.zero_grad(); loss.backward(); self.optim.step()
            self.logger.info('steps=%s recent_reward=%.3f replay=%s', total, float(np.mean(rew_buf)), len(self.replay))
        torch.save(self.model.state_dict(), f'checkpoints/ppo_{self.cfg.env_id.replace("-v4", "").lower()}.pt')

def load_config(path:str)->Config:
    with open(path,'r',encoding='utf-8') as f: data=yaml.safe_load(f)
    return Config(**data)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args=ap.parse_args()
    cfg=load_config(args.config)
    set_seed(cfg.seed)
    PPOTrainer(cfg).train()
