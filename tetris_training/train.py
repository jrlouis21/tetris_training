import multiprocessing as mp
import os
import traceback
from pathlib import Path
from typing import Dict

import gymnasium as gym
import structlog
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from .callbacks import EntropyScheduleCallback, TensorboardCallback
from .environment import TetrisEnv


class TetrisCNNExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for Tetris that uses:
    - CNN for the board state (spatial patterns)
    - MLP for heights, scalar features, and next piece

    This architecture is specifically designed for Tetris where:
    - The board has spatial structure that CNNs can exploit
    - Heights and features are already meaningful representations
    - Next piece is critical for planning
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 256,
    ):
        super().__init__(observation_space, features_dim)

        # CNN for board processing (input: 1x18x10)
        # Deeper network with more filters for better pattern recognition
        self.board_cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 64x9x5
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Calculate CNN output size: 128 channels * 9 * 5 = 5760
        with th.no_grad():
            sample_board = th.zeros(1, 1, 18, 10)
            cnn_out_dim = self.board_cnn(sample_board).shape[1]

        # MLP for heights (10 values)
        self.heights_mlp = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # MLP for scalar features (6 values)
        self.features_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # MLP for next piece (7 values - one-hot encoded)
        self.next_piece_mlp = nn.Sequential(
            nn.Linear(7, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        # Combined processing - larger capacity for complex decision making
        combined_dim = cnn_out_dim + 64 + 64 + 32  # board + heights + features + next_piece
        self.combined_mlp = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),  # Light dropout for regularization
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: Dict[str, th.Tensor]) -> th.Tensor:
        board_features = self.board_cnn(observations["board"])
        heights_features = self.heights_mlp(observations["heights"])
        scalar_features = self.features_mlp(observations["features"])
        next_piece_features = self.next_piece_mlp(observations["next_piece"])

        combined = th.cat([board_features, heights_features, scalar_features, next_piece_features], dim=1)
        return self.combined_mlp(combined)

LOGGER = structlog.get_logger(__file__)

SEED = 42
HEADLESS = True

# Set up directory to store training data
RUN_DIRECTORY = Path("./tetris_training/training_data/")
RUN_DIRECTORY.mkdir(parents=True, exist_ok=True)

MODEL_PATH = RUN_DIRECTORY / "tetris.zip"
VECSCALE_PATH = RUN_DIRECTORY / "vecnormalize.pkl"
GAME_PATH = Path("./roms/tetris.gb")

# Dynamically set the number of CPUs to use for training based on system resources. Up to a maximum of 24 cores.
DEFAULT_ENVS = max(4, min(24, (mp.cpu_count() or 8) // 1))
NUM_CPU = int(os.environ.get("TETRIS_ENVS", DEFAULT_ENVS))


def make_env(rank: int, env_conf: dict, seed: int = 0):
    def _init():
        try:
            # Monitor gives us episode returns/lengths in Infos and for SB3 logs
            env = Monitor(TetrisEnv(**env_conf))
            env.reset(seed=seed + rank)
            return env
        except Exception as e:
            LOGGER.error("Worker failed to create env", rank=rank, exception=e)
            traceback.print_exc()
            raise

    return _init


def build_vecenv(n_envs: int, env_conf: dict, seed: int) -> SubprocVecEnv:
    return SubprocVecEnv(
        [make_env(i, env_conf, seed) for i in range(n_envs)], start_method="spawn"
    )


def main():
    if not GAME_PATH.exists():
        raise FileNotFoundError(f"ROM not found at {GAME_PATH.resolve()}")

    set_random_seed(SEED)

    env_config = dict(
        game_path=str(GAME_PATH),
        headless=HEADLESS,
        max_episode_steps=2_000,
    )

    train_env = build_vecenv(NUM_CPU, env_config, SEED)

    # Reward normalization helps PPO on sparse/peaky rewards.
    # We disable observation normalization since our observations are already
    # well-scaled (0-1 range) and the CNN expects consistent input ranges.
    # Important: we save & reload stats across runs.
    GAMMA = 0.995  # Match the PPO gamma
    if VECSCALE_PATH.exists():
        train_env = VecNormalize.load(str(VECSCALE_PATH), train_env)
        train_env.training = True
        train_env.gamma = GAMMA
    else:
        train_env = VecNormalize(
            train_env,
            norm_obs=False,  # Obs already normalized in environment
            norm_reward=True,  # Reward normalization still helpful
            clip_obs=10.0,
            gamma=GAMMA,
        )

    # Use DummyVecEnv with 1–4 envs; share VecNormalize stats.
    eval_env_raw = DummyVecEnv(
        [make_env(10_000 + i, env_config, SEED) for i in range(2)]
    )
    if VECSCALE_PATH.exists():
        eval_env = VecNormalize.load(str(VECSCALE_PATH), eval_env_raw)
    else:
        # create a fresh wrapper that will receive stats from train wrapper
        eval_env = VecNormalize(
            eval_env_raw,
            training=False,
            norm_obs=False,  # Match train_env settings
            norm_reward=True,
            clip_obs=10.0,
            gamma=GAMMA,
        )
    eval_env.training = False  # VERY important: do not update stats during eval

    # ---- rollout / batch sizing ----
    # Target ~128k transitions/update. Adjust n_steps from n_envs.
    TARGET_ROLLOUT = 128_000
    n_steps = max(128, TARGET_ROLLOUT // NUM_CPU)  # per-env
    # Bigger batch & a couple epochs for PPO stability on larger buffers.
    batch_size = 4096
    n_epochs = 2

    LOGGER.info(
        "trainer-shape",
        n_envs=NUM_CPU,
        n_steps=n_steps,
        rollout_size=n_steps * NUM_CPU,
        batch_size=batch_size,
        n_epochs=n_epochs,
    )

    # ---- callbacks ----
    checkpoint_callback = CheckpointCallback(
        save_freq=(n_steps * NUM_CPU) // 2,  # every ~half update
        save_path=str(RUN_DIRECTORY),
        name_prefix="tetris",
        save_replay_buffer=False,
        save_vecnormalize=True,  # SB3 will save a copy alongside
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(RUN_DIRECTORY / "best"),
        log_path=str(RUN_DIRECTORY / "eval"),
        eval_freq=n_steps * NUM_CPU,
        deterministic=True,
        render=False,
        n_eval_episodes=10,
    )
    tensorboard_callback = TensorboardCallback(train_env)
    # Entropy schedule: start high for exploration, decay more gradually
    entropy_callback = EntropyScheduleCallback(
        initial_ent_coef=0.1,  # Higher exploration at start
        final_ent_coef=0.01,  # Keep some exploration even late in training
        schedule_timesteps=300_000_000,  # Slower decay over 300M steps
    )

    # ---- model (create or load) ----
    # Custom CNN feature extractor for the board + MLP for other features
    policy_kwargs = dict(
        features_extractor_class=TetrisCNNExtractor,
        features_extractor_kwargs=dict(features_dim=256),
        # Separate actor/critic networks after feature extraction
        net_arch=dict(pi=[128, 64], vf=[128, 64]),
        # Use orthogonal initialization for better training stability
        ortho_init=True,
    )

    # Improved hyperparameters for Tetris learning - tuned for new reward structure
    # Starting entropy (will be scheduled by callback)
    ent_coef = 0.1
    # Gamma - slightly higher for longer-term planning
    gamma = 0.99
    # Learning rate with linear decay - slightly lower for stability
    learning_rate = 1e-4

    def lr_schedule(progress_remaining: float) -> float:
        """Linear learning rate schedule with warmup."""
        # Warmup for first 5% of training
        if progress_remaining > 0.95:
            return 0.1 + 0.9 * (1.0 - progress_remaining) / 0.05
        return progress_remaining

    # GAE lambda - slightly lower for faster credit assignment
    gae_lambda = 0.95
    # Clip range for PPO - slightly tighter for more conservative updates
    clip_range = 0.15
    # Value function coefficient - higher to improve value estimation
    vf_coef = 0.75
    # Max gradient norm
    max_grad_norm = 0.5

    if MODEL_PATH.exists():
        LOGGER.info("Loading existing PPO", file=str(MODEL_PATH))
        model = PPO.load(
            str(MODEL_PATH),
            env=train_env,
            device="auto",
            custom_objects={
                # let us tweak a few hparams on resume
                "n_steps": n_steps,
                "batch_size": batch_size,
                "n_epochs": n_epochs,
                "gamma": gamma,
                "ent_coef": ent_coef,
                "gae_lambda": gae_lambda,
                "clip_range": clip_range,
                "vf_coef": vf_coef,
            },
        )
        # If the saved model had different policy arch, we keep it; change later if needed.
    else:
        model = PPO(
            "MultiInputPolicy",
            train_env,
            verbose=1,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            ent_coef=ent_coef,
            learning_rate=lambda progress: learning_rate * lr_schedule(progress),
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            seed=SEED,
            tensorboard_log=str(RUN_DIRECTORY / "tboard"),
            policy_kwargs=policy_kwargs,
            device="auto",
        )

    # ---- train ----
    # SB3 counts timesteps across all envs (i.e., 1 call to .step() adds n_envs to counter)
    total_timesteps = 500_000_000  # start sane; scale once you see learning
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(
            [checkpoint_callback, eval_callback, tensorboard_callback, entropy_callback]
        ),
        progress_bar=True,
    )

    # Save model and VecNormalize stats
    model.save(str(MODEL_PATH))
    train_env.save(str(VECSCALE_PATH))  # persist running mean/var

    # Close up
    eval_env.close()
    train_env.close()


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    LOGGER.info("Beginning new session", n_envs=NUM_CPU)
    main()
