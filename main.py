import argparse
import os
from datetime import datetime
from snack_ai import Agent, SnakeGameAI, plot, Config
from snack_ai.logger import TrainingLogger, TrainingMetrics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Snake AI Agent")

    # Config file
    parser.add_argument("-c", "--config", type=str, default="config.yaml",
                        help="Path to configuration file")

    # Game settings
    parser.add_argument("--width", type=int, help="Game width")
    parser.add_argument("--height", type=int, help="Game height")
    parser.add_argument("--speed", type=int, help="Game speed (FPS)")

    # Model settings
    parser.add_argument("--model-type", type=str, choices=["mlp", "cnn"],
                        help="Model type: mlp or cnn")
    parser.add_argument("--grid-size", type=int,
                        help="Grid size for CNN (e.g., 24)")
    parser.add_argument("--hidden-dim", type=int,
                        help="Hidden layer dimension for MLP")
    parser.add_argument("--learning-rate", type=float,
                        help="Learning rate")

    # Agent settings
    parser.add_argument("--epsilon-start", type=int,
                        help="Starting epsilon for exploration")
    parser.add_argument("--epsilon-threshold", type=int,
                        help="Epsilon threshold for exploration")
    parser.add_argument("--batch-size", type=int,
                        help="Training batch size")
    parser.add_argument("--max-memory", type=int,
                        help="Maximum memory size")

    # Training
    parser.add_argument("--save-path", type=str,
                        help="Path to save model")
    parser.add_argument("--save-filename", type=str,
                        help="Model save filename")

    return parser.parse_args()


def apply_cli_overrides(config, args):
    """Apply command line arguments to config, overriding config file values."""
    overrides = []

    # Game settings
    if args.width is not None:
        config.game.width = args.width
        overrides.append(f"game.width={args.width}")
    if args.height is not None:
        config.game.height = args.height
        overrides.append(f"game.height={args.height}")
    if args.speed is not None:
        config.game.speed = args.speed
        overrides.append(f"game.speed={args.speed}")

    # Model settings
    if args.model_type is not None:
        config.model.model_type = args.model_type
        overrides.append(f"model.model_type={args.model_type}")
    if args.grid_size is not None:
        config.model.grid_size = args.grid_size
        overrides.append(f"model.grid_size={args.grid_size}")
    if args.hidden_dim is not None:
        config.model.hidden_dim = args.hidden_dim
        overrides.append(f"model.hidden_dim={args.hidden_dim}")
    if args.learning_rate is not None:
        config.model.learning_rate = args.learning_rate
        overrides.append(f"model.learning_rate={args.learning_rate}")

    # Agent settings
    if args.epsilon_start is not None:
        config.agent.epsilon_start = args.epsilon_start
        overrides.append(f"agent.epsilon_start={args.epsilon_start}")
    if args.epsilon_threshold is not None:
        config.agent.epsilon_threshold = args.epsilon_threshold
        overrides.append(f"agent.epsilon_threshold={args.epsilon_threshold}")
    if args.batch_size is not None:
        config.agent.batch_size = args.batch_size
        overrides.append(f"agent.batch_size={args.batch_size}")
    if args.max_memory is not None:
        config.agent.max_memory = args.max_memory
        overrides.append(f"agent.max_memory={args.max_memory}")

    # Save settings
    if args.save_path is not None:
        config.model.save_path = args.save_path
        overrides.append(f"model.save_path={args.save_path}")
    if args.save_filename is not None:
        config.model.save_filename = args.save_filename
        overrides.append(f"model.save_filename={args.save_filename}")

    return overrides


def train(config_path: str = "config.yaml"):
    """Train the Snake AI agent.

    Args:
        config_path: Path to configuration file (optional).
    """
    args = parse_args()

    # Use config from args, but allow override
    config_path = args.config

    # Load configuration (falls back to defaults if file doesn't exist)
    if os.path.exists(config_path):
        config = Config.from_yaml(config_path)
        print(f"Loaded configuration from {config_path}")
    else:
        config = Config()
        print("Using default configuration")

    # Apply command line overrides
    overrides = apply_cli_overrides(config, args)
    if overrides:
        print(f"CLI overrides: {', '.join(overrides)}")

    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0

    # Create agent and game with configuration
    agent = Agent(config=config.agent, model_config=config.model)
    game = SnakeGameAI(config=config.game)

    # Initialize training logger
    logger = None
    total_steps = 0
    if config.logging.enabled:
        logger = TrainingLogger(
            log_dir=config.logging.log_dir,
            json_enabled=config.logging.json_enabled,
            csv_enabled=config.logging.csv_enabled,
            console_interval=config.logging.console_interval,
        )
        print(f"Logging enabled: {config.logging.log_dir}")

    # Determine state getter based on model type
    use_cnn = agent.use_cnn
    grid_size = config.model.grid_size if hasattr(config.model, 'grid_size') else 24
    print(f"Using model type: {'CNN' if use_cnn else 'MLP'}")

    def get_state(game_obj):
        if use_cnn:
            return agent.get_grid_state(game_obj, grid_size)
        return agent.get_state(game_obj)

    # Track food reward for resetting steps counter
    food_reward_value = game.food_reward if hasattr(game, 'food_reward') else 10.0

    while True:
        # Get old state
        state_old = get_state(game)
        # Get move
        final_move = agent.get_action(state_old)
        reward, done, score = game.play_step(final_move)
        state_new = get_state(game)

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
            total_steps += game.frame_iteration

            # Curriculum learning: increase food distance every 20 games
            if agent.n_games % 20 == 0:
                game.increase_food_distance()
                print(f"  [Curriculum] Food distance limit: {game.food_distance_limit if game.food_distance_limit > 0 else 'unlimited'}")

            agent.train_long_memory()
            if score > record:
                record = score
                agent.model.save()
            print(f"Game {agent.n_games}, Score {score}, Record {record}")

            # Log metrics
            if logger:
                mean_score = total_score / agent.n_games
                food_limit = game.food_distance_limit if game.food_distance_limit > 0 else 0
                metrics = TrainingMetrics(
                    game_number=agent.n_games,
                    score=score,
                    record=record,
                    mean_score=mean_score,
                    epsilon=agent.epsilon,
                    steps=game.frame_iteration,
                    total_steps=total_steps,
                    food_distance_limit=food_limit,
                    timestamp=datetime.now().isoformat(),
                )
                logger.log(metrics)
                if logger.should_print_detailed(agent.n_games):
                    logger.print_summary(metrics)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores, config.plot)


if __name__ == "__main__":
    train()
