import gymnasium as gym

class MujocoEnvWrapper:
    def __init__(self, env_id:str, reward_scale:float=1.0):
        self.env=gym.make(env_id)
        self.reward_scale=reward_scale
        self.observation_space=self.env.observation_space
        self.action_space=self.env.action_space
    def reset(self):
        return self.env.reset()
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped = reward * self.reward_scale
        info['raw_reward'] = reward
        return obs, shaped, terminated, truncated, info
