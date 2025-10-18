import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Créer l'environnement
env = gym.make("Taxi-v3", render_mode="ansi")

# Paramètres Q-learning
state_space = env.observation_space.n
action_space = env.action_space.n

Q = np.zeros((state_space, action_space))
alpha = 0.1      # taux d'apprentissage
gamma = 0.9      # facteur de discount
epsilon = 1.0    # exploration
epsilon_decay = 0.995
min_epsilon = 0.01
episodes = 2000

rewards = []

# Boucle d'apprentissage
for episode in range(episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        # Choix de l'action (exploration vs exploitation)
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state, :])

        # Exécution de l'action
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Mise à jour de Q-table
        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * np.max(Q[next_state, :]) - Q[state, action]
        )

        state = next_state
        total_reward += reward

    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    rewards.append(total_reward)

# Affichage du résultat
plt.plot(rewards)
plt.title("Evolution du score pendant l'entraînement")
plt.xlabel("Episodes")
plt.ylabel("Score")
plt.show()

print("Apprentissage terminé")
env.close()
