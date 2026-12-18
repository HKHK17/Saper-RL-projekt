from gymnasium.utils.env_checker import check_env
from environment import MinesweeperEnv

env = MinesweeperEnv()
check_env(env, skip_render_check=True)

# Test powtarzalności seed (miny rozstawiają się dopiero przy 1. ruchu)
env.reset(seed=42)
mask = env.action_masks()
assert mask.shape == (env.action_space.n,) and mask.all()
obs1, r1, _, _, info1 = env.step(0)

env.reset(seed=42)
obs2, r2, _, _, _ = env.step(0)
assert (obs1 == obs2).all() and r1 == r2

print("OK! Środowisko gotowe:", r1, info1)
