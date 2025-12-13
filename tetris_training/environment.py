import sys
import traceback
import uuid
from pathlib import Path
from typing import Optional

import gymnasium as gym
import mediapy as media
import numpy as np
import structlog
from pyboy import PyBoy
from pyboy.utils import WindowEvent

logger = structlog.get_logger(__file__)


def count_holes(board: np.ndarray) -> int:
    """Count holes in the board. A hole is an empty cell with a filled cell above it."""
    holes = 0
    for col in range(board.shape[1]):
        found_block = False
        for row in range(board.shape[0]):
            if board[row, col] != 0:
                found_block = True
            elif found_block:
                holes += 1
    return holes


def get_column_heights(board: np.ndarray) -> np.ndarray:
    """Get the height of each column (distance from top to first filled cell)."""
    heights = np.zeros(board.shape[1], dtype=np.int32)
    for col in range(board.shape[1]):
        for row in range(board.shape[0]):
            if board[row, col] != 0:
                heights[col] = board.shape[0] - row
                break
    return heights


def get_bumpiness(heights: np.ndarray) -> int:
    """Calculate bumpiness (sum of absolute differences between adjacent columns)."""
    return int(np.sum(np.abs(np.diff(heights))))


# Mapping of piece IDs to one-hot indices (7 tetromino types)
# Based on PyBoy's tetris wrapper next_tetromino() return values
PIECE_ID_TO_INDEX = {
    0: 0,   # I piece
    1: 1,   # O piece
    2: 2,   # T piece
    3: 3,   # S piece
    4: 4,   # Z piece
    5: 5,   # J piece
    6: 6,   # L piece
}
NUM_PIECE_TYPES = 7


class TetrisEnv(gym.Env):
    def __init__(
        self,
        game_path: str,
        action_frames: int = 16,  # Reduced from 24 for faster piece placement
        max_episode_steps: int = 5_000,
        death_penalty: float = -10.0,  # Stronger death penalty
        line_cleared_reward: float = 10.0,  # Increased: (lines^2) * 10 = 10/40/90/160
        score_increase_reward: float = 0.0,  # reward = amount of score increase * score_increase_reward
        level_increase_reward: float = 5.0,  # Reduced - level is less important than lines
        # Reward shaping parameters - rebalanced for better learning
        hole_penalty: float = -2.0,  # Stronger penalty per new hole
        height_penalty: float = -0.1,  # Stronger penalty for height increase
        bumpiness_penalty: float = -0.05,  # Moderate penalty for uneven surface
        survival_reward: float = 0.0,  # Removed - was dominating reward signal
        piece_placed_reward: float = 0.0,  # Removed - was dominating reward signal
        # New: reward for cleaning up the board
        hole_cleared_reward: float = 1.0,  # Reward for clearing holes via line clears
        height_decreased_reward: float = 0.05,  # Small reward for reducing height
        well_placed_bonus: float = 0.5,  # Bonus for placing pieces that don't create holes
        max_score: float = 1_000_000.0,
        max_lines: float = 500.0,
        max_level: float = 20.0,
        headless: bool = True,
        record_video: bool = False,
        video_output_path: str = "./videos/",
        video_output_name: str = None,
    ):
        """A gymnasium Env for training an agent to play Tetris using PyBoy.

        Args:
            game_path (str): The path to the game '.gb' file.
            action_frames (int, optional): The total number of frames between actions (including the action itself). Defaults to 24.
            max_episode_steps (int, optional): The maximum number of steps for the episode. Defaults to 5_000.
            death_penalty (float, optional): The penalty incurred when reaching the 'Game Over' screen. Defaults to -5.0.
            line_cleared_reward (float, optional): The reward received per line cleared. Defaults to 1.0.
            max_lines (float, optional): Used to normalize the lines value in the training data. Defaults to 500.0.
            max_level (float, optional): Used to normalize the level value in the training data. Defaults to 20.0.
            headless (bool, optional): When running in headless mode, the game display will not be rendered. Defaults to True.
            record_video (bool, optional): Records a video of the episode. Defaults to False.
            video_output_path (str, optional): Set an output path for the video. Defaults to None.
            video_output_name (str, optional): Set a custom name for the saved video. Defaults to None.
        """
        super().__init__()

        self.instance_id = str(uuid.uuid4())[:8]  # A unique instance indicator
        self.total_steps = 0  # Keep track of the total steps taken during each run

        # Viewing / Recording Settings
        self.headless = headless
        self.record_video = record_video
        self.render_screen = self.headless or self.record_video
        self.full_frame_writer = None
        self.video_output_path = video_output_path
        self.video_output_name = video_output_name
        self.matrix_shape = (18, 10)  # Size of the actual game spaces where pieces drop

        # Run settings
        self.action_frames = (
            action_frames  # Number of frames total to wait after each action
        )
        self.max_episode_steps = max_episode_steps
        self.death_penalty = death_penalty
        self.line_cleared_reward = line_cleared_reward
        self.score_increase_reward = score_increase_reward
        self.level_increase_reward = level_increase_reward
        # New reward shaping parameters
        self.hole_penalty = hole_penalty
        self.height_penalty = height_penalty
        self.bumpiness_penalty = bumpiness_penalty
        self.survival_reward = survival_reward
        self.piece_placed_reward = piece_placed_reward
        self.hole_cleared_reward = hole_cleared_reward
        self.height_decreased_reward = height_decreased_reward
        self.well_placed_bonus = well_placed_bonus
        self.max_lines = max_lines
        self.max_score = max_score
        self.max_level = max_level

        # Valid actions the model is able to perform. Includes a "No Operation" None value,
        # so the Model can choose to wait instead of being forced to perform an action each step.
        self.valid_actions = [
            None,  # No Operation
            WindowEvent.PRESS_ARROW_DOWN,
            WindowEvent.PRESS_ARROW_LEFT,
            WindowEvent.PRESS_ARROW_RIGHT,
            WindowEvent.PRESS_ARROW_UP,
            WindowEvent.PRESS_BUTTON_A,
            WindowEvent.PRESS_BUTTON_B,
        ]
        self.release_actions = [
            None,  # No Operation
            WindowEvent.RELEASE_ARROW_DOWN,
            WindowEvent.RELEASE_ARROW_LEFT,
            WindowEvent.RELEASE_ARROW_RIGHT,
            WindowEvent.RELEASE_ARROW_UP,
            WindowEvent.RELEASE_BUTTON_A,
            WindowEvent.RELEASE_BUTTON_B,
        ]

        # List of integers the model is able to choose from for valid actions
        self.action_space = gym.spaces.Discrete(len(self.valid_actions))

        self.game_path = game_path
        self._init_pyboy()

        # Start the inital gameplay loop.
        self.tetris.start_game()
        self.pyboy.tick(1, False)  # ensure VRAM is fresh

        # PyBoy includes a Tetris Wrapper (self.tetris), which gives us various stats during each frame
        # such as lines cleared, score, and level. We will also use this to get a 2D Array of
        # The game board.
        self._update_prev_values()

        # Enhanced observation space with additional features for better learning
        self.observation_space = gym.spaces.Dict(
            {
                # Board state - shape (1, 18, 10) for CNN compatibility
                "board": gym.spaces.Box(
                    low=0, high=1, shape=(1, *self.matrix_shape), dtype=np.float32
                ),
                # Column heights - normalized, shape (10,)
                "heights": gym.spaces.Box(
                    low=0.0, high=1.0, shape=(10,), dtype=np.float32
                ),
                # Scalar features: score, lines, level, holes, bumpiness, max_height
                "features": gym.spaces.Box(
                    low=0.0, high=1.0, shape=(6,), dtype=np.float32
                ),
                # Next piece - one-hot encoded (7 piece types)
                "next_piece": gym.spaces.Box(
                    low=0.0, high=1.0, shape=(NUM_PIECE_TYPES,), dtype=np.float32
                ),
            }
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.instance_id = str(uuid.uuid4())[:8]  # A unique instance indicator

        # reset_game accepts an 8-bit integer seed for its internal time divider register
        # seed is manipulated to keep the lowest 8 bits of seed
        if seed:
            seed = seed & 0xFF

        self.tetris.reset_game(timer_div=seed)

        # tick once to settle memory/VRAM before sampling obs and counters
        self.pyboy.tick(1, False)

        # Reset all values from previous run
        self.total_steps = 0
        self._update_prev_values()

        return self._obs_dict(), {}

    def step(self, action: int):
        """A single step performed by the agent. In each step the agent may perform one action."""

        # During the first step, begin recording video
        if self.record_video and self.total_steps == 0:
            self.start_video()

        self._send_action(action)
        self.total_steps += 1
        reward = 0.0

        terminated = self.tetris.game_over()
        if terminated:
            reward += self.death_penalty
            if self.record_video:
                self.stop_video()

        truncated = False
        if (self.max_episode_steps is not None) and (
            self.total_steps >= self.max_episode_steps
        ):
            truncated = True

        reward += self._calculate_reward()

        self._update_prev_values()
        obs = self._obs_dict()

        info = {
            "terminated": terminated,
            "truncated": truncated,
            "reward": reward,
        }
        if terminated:
            info.update(
                {
                    "lines": self._prev_lines,
                    "score": self._prev_score,
                    "level": self._prev_level,
                    "steps": self.total_steps,
                }
            )
        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        """Render a single game frame."""
        frame = self.pyboy.screen.ndarray
        frame = frame[:, :, 0]
        return np.ascontiguousarray(frame.astype(np.uint8))

    def close(self):
        self.pyboy.stop()

    ####################
    # HELPER FUNCTIONS #
    ####################

    def _init_pyboy(self):
        # Initialize the PyBoy Instance
        window = "null" if self.headless else "SDL2"
        self.pyboy = PyBoy(
            self.game_path,
            window=window,
        )
        self.tetris = self.pyboy.game_wrapper

        if self.headless:
            # Run the game at 6x normal speed
            self.pyboy.set_emulation_speed(0)

        # Sets the Game Area Mapping; mapping_minimal will result in a simple Binary mapping (0=empty square, 1=filled square)
        # Can be changed to mapping_compressed which provides greater detail between different tetronimo types.
        self.tetris.game_area_mapping(self.tetris.mapping_minimal, 0)

    def _obs_dict(self) -> dict:
        """Return a normalized dictionary of observation values.

        Enhanced observations include:
        - Board state (normalized, with channel dimension for CNN)
        - Column heights (normalized)
        - Features: score, lines, level, holes, bumpiness, max_height (all normalized)
        - Next piece (one-hot encoded)
        """
        board = np.asarray(self.tetris.game_area(), dtype=np.float32)
        heights = get_column_heights(board.astype(np.uint8))
        holes = count_holes(board.astype(np.uint8))
        bumpiness = get_bumpiness(heights)
        max_height = heights.max() if len(heights) > 0 else 0

        # Get next piece as one-hot encoding
        next_piece_one_hot = np.zeros(NUM_PIECE_TYPES, dtype=np.float32)
        try:
            next_piece_id = self.tetris.next_tetromino()
            if next_piece_id in PIECE_ID_TO_INDEX:
                next_piece_one_hot[PIECE_ID_TO_INDEX[next_piece_id]] = 1.0
        except Exception:
            # If we can't get next piece, leave as zeros
            pass

        return {
            # Board with channel dimension for CNN - shape (1, 18, 10)
            "board": board.reshape(1, *self.matrix_shape),
            # Normalized column heights
            "heights": (heights / self.matrix_shape[0]).astype(np.float32),
            # Combined features vector
            "features": np.array(
                [
                    self.tetris.score / self.max_score,
                    self.tetris.lines / self.max_lines,
                    self.tetris.level / self.max_level,
                    min(holes / 20.0, 1.0),  # normalize holes (cap at 20)
                    min(bumpiness / 30.0, 1.0),  # normalize bumpiness (cap at 30)
                    max_height / self.matrix_shape[0],  # normalize max height
                ],
                dtype=np.float32,
            ),
            # Next piece one-hot encoded
            "next_piece": next_piece_one_hot,
        }

    def _update_prev_values(self) -> None:
        """Update the 'previous' game data values before going to the next step."""
        self._prev_lines = int(self.tetris.lines)
        self._prev_score = int(self.tetris.score)
        self._prev_level = int(self.tetris.level)
        self._prev_board: np.ndarray = np.asarray(self.tetris.game_area(), dtype=np.uint8)
        self._prev_holes = count_holes(self._prev_board)
        self._prev_heights = get_column_heights(self._prev_board)
        self._prev_bumpiness = get_bumpiness(self._prev_heights)
        self._prev_max_height = int(self._prev_heights.max()) if len(self._prev_heights) > 0 else 0
        self._prev_piece_count = self._count_filled_cells(self._prev_board)
        self._game_over = bool(self.tetris.game_over())

    def _count_filled_cells(self, board: np.ndarray) -> int:
        """Count the number of filled cells on the board."""
        return int(np.sum(board != 0))

    def _send_action(self, action: int) -> None:
        """Manage an action being executed."""

        press = self.valid_actions[action]
        release = self.release_actions[action]

        # When no action is performed, progress by the allotted frames then return
        if press is None:
            self.pyboy.tick(self.action_frames, self.render_screen)
            return

        self.pyboy.send_input(press)
        self.pyboy.tick(self.action_frames // 2, self.render_screen)

        self.pyboy.send_input(release)
        self.pyboy.tick(self.action_frames // 2, self.render_screen)

        if self.record_video:
            self.add_video_frame()

    def _calculate_reward(self) -> float:
        """Calculate a reward value based on the performed action.

        Rebalanced reward shaping focused on:
        - Strong quadratic reward for clearing lines (the primary objective)
        - Significant penalties for creating holes and increasing height
        - Rewards for cleaning up the board (clearing holes, reducing height)
        - Bonus for well-placed pieces that don't create holes
        """
        current_lines = self.tetris.lines
        current_score = self.tetris.score
        current_level = self.tetris.level
        current_board = np.asarray(self.tetris.game_area(), dtype=np.uint8)
        current_holes = count_holes(current_board)
        current_heights = get_column_heights(current_board)
        current_bumpiness = get_bumpiness(current_heights)
        current_max_height = int(current_heights.max()) if len(current_heights) > 0 else 0
        current_piece_count = self._count_filled_cells(current_board)

        # === Primary rewards (dominant signal) ===
        lines_cleared = max(current_lines - self._prev_lines, 0)
        # Quadratic scaling: 1=10, 2=40, 3=90, 4(Tetris)=160
        lines_reward = (lines_cleared ** 2) * self.line_cleared_reward

        score_reward = (
            max(current_score - self._prev_score, 0) * self.score_increase_reward
        )
        level_reward = (
            max(current_level - self._prev_level, 0) * self.level_increase_reward
        )

        # === Hole management (critical for good Tetris play) ===
        hole_delta = current_holes - self._prev_holes
        if hole_delta > 0:
            # Penalize creating new holes - scaled by current hole count
            # More holes = bigger penalty for adding more
            hole_reward = hole_delta * self.hole_penalty * (1 + current_holes / 10)
        elif hole_delta < 0:
            # Reward clearing holes (via line clears)
            hole_reward = abs(hole_delta) * self.hole_cleared_reward
        else:
            hole_reward = 0.0

        # === Height management ===
        height_delta = current_max_height - self._prev_max_height
        if height_delta > 0:
            # Penalize increasing height - exponential scaling as board fills
            # Low board (height < 8): minor penalty
            # Mid board (8-12): moderate penalty
            # High board (12+): severe penalty
            height_scale = 1.0 + max(0, (current_max_height - 8)) * 0.5
            height_reward = height_delta * self.height_penalty * height_scale
        elif height_delta < 0:
            # Reward reducing height (via line clears)
            height_reward = abs(height_delta) * self.height_decreased_reward
        else:
            height_reward = 0.0

        # === Bumpiness penalty (encourage flat surfaces) ===
        bumpiness_delta = current_bumpiness - self._prev_bumpiness
        if bumpiness_delta > 0:
            bumpiness_reward = bumpiness_delta * self.bumpiness_penalty
        else:
            # Small reward for reducing bumpiness
            bumpiness_reward = abs(bumpiness_delta) * 0.01

        # === Well-placed piece bonus ===
        # Reward pieces that don't create holes and keep the board tidy
        well_placed_bonus = 0.0
        piece_was_placed = current_piece_count != self._prev_piece_count or lines_cleared > 0
        if piece_was_placed and hole_delta <= 0 and current_max_height < 14:
            well_placed_bonus = self.well_placed_bonus
            # Extra bonus if bumpiness also didn't increase
            if bumpiness_delta <= 0:
                well_placed_bonus += 0.25

        # Small survival reward (minimal to not dominate)
        survival = self.survival_reward

        total_reward = (
            lines_reward
            + score_reward
            + level_reward
            + hole_reward
            + height_reward
            + bumpiness_reward
            + well_placed_bonus
            + survival
        )

        return total_reward

    ###################
    # VIDEO RECORDING #
    ###################

    def add_video_frame(self):
        self.full_frame_writer.add_image(self.render())

    def start_video(self):
        if self.full_frame_writer is not None:
            self.full_frame_writer.close()

        video_name = (self.video_output_name or "tetris-run-") + str(self.instance_id)

        base_dir = Path(self.video_output_path)
        base_dir.mkdir(exist_ok=True)
        full_name = Path(video_name).with_suffix(".mp4")
        self.full_frame_writer = media.VideoWriter(
            base_dir / full_name, (144, 160), fps=60, input_format="gray"
        )
        self.full_frame_writer.__enter__()

    def stop_video(self):
        if self.full_frame_writer is not None:
            try:
                self.full_frame_writer.__exit__(None, None, None)
            except Exception as e:
                print("VideoWriter close failed:", e, file=sys.stderr)
                traceback.print_exc()
            finally:
                self.full_frame_writer = None
