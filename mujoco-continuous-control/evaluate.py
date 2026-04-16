import argparse, numpy as np, torch
from train import ActorCritic
from envs.mujoco_wrapper import MujocoEnvWrapper

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--env-id', required=True)
    ap.add_argument('--episodes', type=int, default=5)
    args=ap.parse_args()
    env=MujocoEnvWrapper(args.env_id)
    model=ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    model.eval()
    returns=[]; lengths=[]
    for _ in range(args.episodes):
        obs,_=env.reset(); done=False; total=0; steps=0
        while not done:
            with torch.no_grad():
                mean,_,_=model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
            obs,rew,term,trunc,_=env.step(mean.squeeze(0).numpy())
            done=term or trunc; total+=rew; steps+=1
        returns.append(total); lengths.append(steps)
    print({'mean_return': float(np.mean(returns)), 'std_return': float(np.std(returns)), 'mean_ep_len': float(np.mean(lengths))})
if __name__=='__main__': main()
