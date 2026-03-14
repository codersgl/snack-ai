import os
from snack_ai import Agent, SnakeGameAI, plot, Config


def train(config_path: str = "config.yaml"):
    """Train the Snake AI agent.

    Args:
        config_path: Path to configuration file (optional).
    """
    # Load configuration (falls back to defaults if file doesn't exist)
    config_path = config_path or "config.yaml"
    if os.path.exists(config_path):
        config = Config.from_yaml(config_path)
        print(f"Loaded configuration from {config_path}")
    else:
        config = Config()
        print("Using default configuration")

    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0

    # Create agent and game with configuration
    agent = Agent(config=config.agent, model_config=config.model)
    game = SnakeGameAI(config=config.game)

    # Track food reward for resetting steps counter
    food_reward_value = game.food_reward if hasattr(game, 'food_reward') else 10.0

    while True:
        # Get old state
        state_old = agent.get_state(game)
        # Get move
        final_move = agent.get_action(state_old)
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # Track steps since last food
        agent.increment_steps()
        if reward == food_reward_value:
            agent.reset_steps_since_food()

        # Train short memory of agent
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # Remember
        agent.remember(state_old, final_move, reward, state_new, done)
        if done:
            # Train long memory, plot result
            game.reset()
            agent.n_games += 1

            # Curriculum learning: increase food distance every 20 games
            if agent.n_games % 20 == 0:
                game.increase_food_distance()
                print(f"  [Curriculum] Food distance limit: {game.food_distance_limit if game.food_distance_limit > 0 else 'unlimited'}")

            agent.train_long_memory()
            if score > record:
                record = score
                agent.model.save()
            print(f"Game {agent.n_games}, Score {score}, Record {record}")

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores, config.plot)


if __name__ == "__main__":
    train()
