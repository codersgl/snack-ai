import pytest
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # Use dummy driver for headless testing

from snack_ai.game import SnakeGameAI, Direction, Point
from snack_ai.config import GameConfig


class TestSnakeGameAI:
    def test_game_init_default(self):
        game = SnakeGameAI()
        assert game.w == 640
        assert game.h == 480
        assert game.block_size == 20

    def test_game_init_with_params(self):
        game = SnakeGameAI(w=800, h=600)
        assert game.w == 800
        assert game.h == 600

    def test_game_init_with_config(self):
        config = GameConfig(width=1024, height=768, block_size=25, speed=60)
        game = SnakeGameAI(config=config)
        assert game.w == 1024
        assert game.h == 768
        assert game.block_size == 25
        assert game.speed == 60

    def test_game_reset(self):
        game = SnakeGameAI()
        game.reset()
        assert game.direction == Direction.RIGHT
        assert game.score == 0
        assert len(game.snake) == 3
        assert game.food is not None

    def test_game_place_food(self):
        game = SnakeGameAI()
        game._place_food()
        assert game.food is not None
        # Food should be within bounds
        assert 0 <= game.food.x < game.w
        assert 0 <= game.food.y < game.h

    def test_game_collision_with_self(self):
        game = SnakeGameAI()
        # Create snake where head is in the body
        game.snake = [
            Point(80, 100),
            Point(100, 100),
            Point(80, 100),
        ]
        game.head = Point(80, 100)  # Head at same position as snake[1]
        game.direction = Direction.RIGHT
        assert game.is_collision() == True

    def test_game_collision_with_wall(self):
        game = SnakeGameAI(w=640, h=480)
        # Test right wall
        assert game.is_collision(Point(640, 100)) == True
        # Test left wall
        assert game.is_collision(Point(-20, 100)) == True
        # Test bottom wall
        assert game.is_collision(Point(100, 480)) == True
        # Test top wall
        assert game.is_collision(Point(100, -20)) == True

    def test_game_no_collision(self):
        game = SnakeGameAI(w=640, h=480)
        assert game.is_collision(Point(100, 100)) == False

    def test_game_move_straight(self):
        game = SnakeGameAI()
        game.direction = Direction.RIGHT
        game.head = Point(100, 100)
        game._move([1, 0, 0])  # straight
        assert game.head.x == 120
        assert game.head.y == 100

    def test_game_move_right(self):
        game = SnakeGameAI()
        game.direction = Direction.RIGHT
        game.head = Point(100, 100)
        game._move([0, 1, 0])  # right turn
        assert game.direction == Direction.DOWN
        assert game.head.x == 100
        assert game.head.y == 120

    def test_game_move_left(self):
        game = SnakeGameAI()
        game.direction = Direction.RIGHT
        game.head = Point(100, 100)
        game._move([0, 0, 1])  # left turn
        assert game.direction == Direction.UP
        assert game.head.x == 100
        assert game.head.y == 80


class TestDirection:
    def test_direction_values(self):
        assert Direction.RIGHT.value == 1
        assert Direction.LEFT.value == 2
        assert Direction.UP.value == 3
        assert Direction.DOWN.value == 4


class TestPoint:
    def test_point_creation(self):
        pt = Point(10, 20)
        assert pt.x == 10
        assert pt.y == 20

    def test_point_equality(self):
        pt1 = Point(10, 20)
        pt2 = Point(10, 20)
        assert pt1 == pt2
