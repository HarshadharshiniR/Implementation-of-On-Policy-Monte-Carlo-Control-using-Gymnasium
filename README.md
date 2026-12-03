# Implementation-of-On-Policy-Monte-Carlo-Control-using-Gymnasium
---

## Aim

To implement **Monte Carlo Control** using the Gymnasium `FrozenLake-v1` environment and learn an improved policy by estimating the action-value function from complete episodes.

---

## Problem Statement

The `FrozenLake-v1` environment consists of frozen tiles, holes, a start state, and a goal state. The agent must learn a policy that helps it reach the goal while avoiding holes.

The objective of this experiment is to:

1. Generate complete episodes using the Gymnasium environment.
2. Estimate the action-value function $Q(s,a)$ using Monte Carlo returns.
3. Use epsilon-greedy action selection for exploration and exploitation.
4. Improve the policy based on the learned Q-values.
5. Display the final Q-table, estimated state-value function, learned policy, and learning curve.

---

## Software Requirements

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description







## Theory

Monte Carlo methods learn from **complete episodes**. An episode is a sequence of states, actions, and rewards:

$$
S_0, A_0, R_1, S_1, A_1, R_2, \ldots, S_T
$$

The return from time step $t$ is:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
$$

Monte Carlo Control estimates the action-value function:

$$
Q(s,a)
$$

The incremental update rule is:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[G_t - Q(s,a)\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $s$ | Current state |
| $a$ | Action taken in state $s$ |
| $G_t$ | Return from time step $t$ |
| $Q(s,a)$ | Action-value estimate |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |

---

## Epsilon-Greedy Policy

Monte Carlo Control uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1 - \epsilon$, the agent exploits by selecting the action with the highest Q-value.

The greedy action is selected as:

$$
a = \arg\max_a Q(s,a)
$$

The final learned policy is:

$$
\pi(s) = \arg\max_a Q(s,a)
$$

---

## Algorithm

Start the FrozenLake-v1 environment.
Initialize the Q-table with zeros.
Set the learning rate, discount factor, epsilon, and number of episodes.
Reset the environment to obtain the initial state.
Select an action using the epsilon-greedy policy.
Execute the action in the environment.
Store the state, action, and reward.
Continue until the episode terminates.
Traverse the stored episode backwards.
Calculate the return for each state-action pair.
Update the corresponding Q-value.
Reduce epsilon gradually while maintaining a minimum value.
Repeat the process for the specified number of episodes.
Calculate the state-value function from the maximum Q-value of each state.
Generate the final learned policy using the maximum Q-value.
Display the Q-table, state-value function, learned policy, average reward, and learning curve.
Close the environment.





## Python Program

-------------------------------------------------
#### Monte Carlo Control


```
# ============================================================
# IMPLEMENTATION OF ON-POLICY MONTE CARLO CONTROL
# USING GYMNASIUM FROZENLAKE-V1
# ============================================================

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. Create Environment
# ------------------------------------------------------------

env = gym.make(
    "FrozenLake-v1",
    is_slippery=False
)

n_states = env.observation_space.n
n_actions = env.action_space.n

print("Number of States :", n_states)
print("Number of Actions:", n_actions)


# ------------------------------------------------------------
# 2. Initialize Q-table
# ------------------------------------------------------------

Q = np.zeros((n_states, n_actions))


# ------------------------------------------------------------
# 3. Parameters
# ------------------------------------------------------------

alpha = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

num_episodes = 10000

# Store reward obtained in every episode
episode_rewards = []


# ------------------------------------------------------------
# 4. Epsilon-Greedy Action Selection
# ------------------------------------------------------------

def epsilon_greedy_action(state, epsilon):

    # Exploration
    if np.random.random() < epsilon:
        return env.action_space.sample()

    # Exploitation
    return np.argmax(Q[state])


# ------------------------------------------------------------
# 5. Monte Carlo Control
# ------------------------------------------------------------

for episode in range(num_episodes):

    # Reset environment
    state, info = env.reset()

    # Store:
    # (state, action, reward)
    episode_data = []

    total_reward = 0

    terminated = False
    truncated = False


    # --------------------------------------------------------
    # Generate Complete Episode
    # --------------------------------------------------------

    while not terminated and not truncated:

        # Select action using epsilon-greedy policy
        action = epsilon_greedy_action(
            state,
            epsilon
        )

        # Execute action
        next_state, reward, terminated, truncated, info = env.step(
            action
        )

        # Store experience
        episode_data.append(
            (state, action, reward)
        )

        # Accumulate reward
        total_reward += reward

        # Move to next state
        state = next_state


    # --------------------------------------------------------
    # Calculate Return and Update Q-table
    # --------------------------------------------------------

    G = 0

    # Traverse the episode backwards
    for state, action, reward in reversed(episode_data):

        # Calculate discounted return
        G = reward + gamma * G

        # Incremental Monte Carlo update
        Q[state, action] = (
            Q[state, action]
            + alpha * (G - Q[state, action])
        )


    # --------------------------------------------------------
    # Store Episode Reward
    # --------------------------------------------------------

    episode_rewards.append(total_reward)


    # --------------------------------------------------------
    # Decay Epsilon
    # --------------------------------------------------------

    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )


# ============================================================
# 6. Calculate State-Value Function
# ============================================================

state_values = np.max(Q, axis=1)


# ============================================================
# 7. Calculate Learned Policy
# ============================================================

optimal_policy = np.argmax(Q, axis=1)


# ============================================================
# 8. Display Results
# ============================================================

def print_policy(policy):

    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [
            action_symbols[action]
            for action in policy
        ]
    ).reshape(4, 4)

    print("\nName: Harshadharshini R ")
    print("Register Number: 212224230089")

    print("\nLearned Policy:")
    print(policy_grid)


def print_value_function(values):

    print("\nEstimated State-Value Function:")

    print(
        np.round(
            values.reshape(4, 4),
            3
        )
    )


# ------------------------------------------------------------
# Final Q-table
# ------------------------------------------------------------

print("\nFinal Q-table:")

print(
    np.round(
        Q,
        3
    )
)


# ------------------------------------------------------------
# State-Value Function
# ------------------------------------------------------------

print_value_function(
    state_values
)


# ------------------------------------------------------------
# Learned Policy
# ------------------------------------------------------------

print_policy(
    optimal_policy
)


# ------------------------------------------------------------
# Average Reward
# ------------------------------------------------------------

average_reward = np.mean(
    episode_rewards[-1000:]
)

print(
    "\nAverage reward over last 1000 episodes:",
    round(average_reward, 3)
)


# ============================================================
# 9. Learning Curve
# ============================================================

window = 100

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)


plt.figure(figsize=(10, 5))

plt.plot(
    moving_average
)

plt.xlabel("Episode")
plt.ylabel("Average Reward")

plt.title(
    "On-Policy Monte Carlo Control Learning Curve"
)

plt.grid(True)

plt.show()


# ============================================================
# 10. Close Environment
# ============================================================

env.close()



```

---

## Output

<img width="1701" height="638" alt="image" src="https://github.com/user-attachments/assets/aca1cbcb-da41-446a-a81e-7f9053c06f0b" />

<img width="1665" height="681" alt="image" src="https://github.com/user-attachments/assets/ef292fa9-fc67-435a-919b-80d42c9594ce" />


---

## Result
```

The On-Policy Monte Carlo Control algorithm was successfully implemented using the Gymnasium FrozenLake-v1 environment. The agent learned Q-values and an improved policy through complete episode returns and epsilon-greedy exploration.



```
---

## Inference
```

The learned Q-table shows the estimated value of each action in every state. The average reward of 0.958 over the last 1000 episodes indicates that the agent learned an effective policy for reaching the goal while avoiding the holes.





```





---

