"""Physical constants shared by assets and task geometry.

Keep this module dependency-free: both the MJCF builders and the torch-only MDP tests
import it, so it must not pull in mujoco/warp/mjlab.
"""

# Baoding ball radius. Source asset: assets/shadow_hand/objects/baoding/ball.xml
# (`size="0.02625"`); the same value is the default of get_baoding_ball_spec().
BAODING_BALL_RADIUS: float = 0.02625
