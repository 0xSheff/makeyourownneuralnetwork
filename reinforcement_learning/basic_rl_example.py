import gymnasium as gym

def main():
    # 1. Create the environment.
    # CartPole-v1 is a classic task where the goal is to balance a pole on a moving cart.
    env = gym.make("CartPole-v1", render_mode="human")

    # 2. Get the initial observation.
    observation, info = env.reset(seed=42)

    for step in range(1000):
        # 3. Policy: The agent selects an action. 
        # In this basic example, the agent uses a random policy.
        # env.action_space.sample() returns a random action (e.g., 0 - push left, 1 - push right).
        action = env.action_space.sample()

        # 4. The agent performs the action in the environment and receives a new observation,
        # a reward, and information about whether the episode has terminated.
        observation, reward, terminated, truncated, info = env.step(action)

        # If the pole falls (terminated) or the step limit is reached (truncated):
        if terminated or truncated:
            print(f"Episode finished after {step} steps. Resetting environment...")
            # Reset the environment to its initial state
            observation, info = env.reset()

    # Close the window when done
    env.close()

if __name__ == "__main__":
    main()
