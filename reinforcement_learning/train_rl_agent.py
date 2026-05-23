import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import time

def main():
    # 1. Create a training environment (without rendering for speed)
    env = gym.make("CartPole-v1")
    env = Monitor(env) # Wrap the environment to correctly gather metrics
    
    # 2. Initialize the agent. 
    # We use the PPO (Proximal Policy Optimization) algorithm.
    # MlpPolicy means the policy is based on a Multi-Layer Perceptron (neural network).
    print("Starting agent training...")
    model = PPO("MlpPolicy", env, verbose=1)
    
    # 3. Train the agent. 20000 timesteps is usually enough for the CartPole task.
    model.learn(total_timesteps=20000)
    
    # Save the trained model to a file
    model.save("ppo_cartpole")
    print("Training complete, model saved as 'ppo_cartpole.zip'!")
    
    # 4. Evaluate how well the agent has learned
    # Test it on 10 episodes and calculate the mean reward
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
    print(f"Mean reward after training: {mean_reward} +/- {std_reward}")
    
    # Close the training environment
    env.close()

    # 5. Demonstrate the trained agent with visualization
    print("Starting demonstration of the trained agent...")
    demo_env = gym.make("CartPole-v1", render_mode="human")
    obs, info = demo_env.reset()
    
    for i in range(1000):
        # The agent uses its learned policy.
        # deterministic=True means it chooses the best action without randomness.
        action, _states = model.predict(obs, deterministic=True)
        
        # Convert action to int to prevent gymnasium errors, and add a delay
        obs, reward, terminated, truncated, info = demo_env.step(int(action))
        time.sleep(0.02) # Slow down the visualization (approx. 50 frames/sec)
        
        if terminated or truncated:
            obs, info = demo_env.reset()
            
    demo_env.close()

if __name__ == "__main__":
    main()
