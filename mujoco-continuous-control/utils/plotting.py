import matplotlib.pyplot as plt

def plot_rewards(rewards, save_path='reward_curve.png'):
    plt.figure(figsize=(8,4))
    plt.plot(rewards)
    plt.xlabel('Episode')
    plt.ylabel('Return')
    plt.tight_layout()
    plt.savefig(save_path)
