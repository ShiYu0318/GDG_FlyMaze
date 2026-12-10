import numpy as np
from gymnasium.spaces import Box
from stable_baselines3.common.buffers import ReplayBuffer

from flymaze.demo_sac import BalancedReplay


def test_replay_keeps_half_demos_and_bootstraps_timeouts() -> None:
    spaces = (Box(0, 1, (7,), np.float32), Box(-1, 1, (2,), np.float32))
    online = BalancedReplay(2, *spaces, device="cpu")
    offline = ReplayBuffer(2, *spaces, device="cpu")
    online.demonstrations = offline
    for buffer, reward, timeout in ((online, -1, True), (offline, 100, False)):
        buffer.add(
            np.zeros(7),
            np.ones(7),
            np.zeros(2),
            np.array([reward]),
            np.array([True]),
            [{"TimeLimit.truncated": timeout}],
        )
    batch = online.sample(64)
    np.testing.assert_array_equal(batch.rewards.flatten(), [100] * 32 + [-1] * 32)
    np.testing.assert_array_equal(batch.dones.flatten(), [1] * 32 + [0] * 32)
