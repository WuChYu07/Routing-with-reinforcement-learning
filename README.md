# RIRL-Router — Reinforcement Learning for VLSI Physical Design Routing

Undergraduate capstone project, Department of Computer Science and Information
Engineering, Chung Yuan Christian University (中原大學資訊工程學系, 112 學年度專題).

Detailed routing in VLSI physical design — connecting circuit components with
metal traces while avoiding DRC (Design Rule Check) violations — is traditionally
solved with heuristic/graph algorithms (Dijkstra, A*, Lee) or supervised learning.
Supervised approaches need large labeled datasets that are hard to get in an
industry where design data is proprietary and competitive. This project frames
routing as a reinforcement learning problem instead: an agent learns to route by
interacting with a simulated grid environment, requiring no labeled training data.

## Approach

Three RL formulations were implemented and compared, each addressing the
previous version's failure mode:

| Version | Algorithm | State features | Model pretraining | Result |
|---|---|---|---|---|
| RIRL-router v1 | Q-learning (Q-table) | agent position, goal position | No | Works on tiny grids; state space explodes past a couple of nets |
| RIRL-router v2 | DQN | position + Manhattan distance | No | Handles small grids (5x5) but fails to scale to 20x20 / more nets |
| RIRL-router v3 | PPO (Actor-Critic) + CNN | 9x9 local FOV (4 channels) + Manhattan distance | Behavior cloning from expert demonstrations | Best result: routes 5 nets on a 20x20 grid with zero short-circuit violations |

**RIRL-router v3** (the version implemented in this repo) observes a 9x9
field-of-view around the agent with 4 channels — obstacles, other agents'
positions, other agents' goals, and the agent's own goal — plus the Manhattan
distance to its goal. A CNN encodes the FOV, feeding a shared trunk that
branches into a policy head and a value head (Actor-Critic). Training starts
from a behavior-cloning warm start (imitating expert-generated routes) before
switching to PPO with GAE advantages and a clipped surrogate objective, which
cut down the long random-exploration phase that made the DQN version slow to
converge.

## Code layout

- **`routing_gym.py`** — custom Gym-style environment: 20x20 grid world,
  multi-agent state (positions, goals, paths), the 9x9/4-channel observation
  construction, and the reward function (step / collision / goal rewards).
- **`Net.py`** — `ACNetwork`: CNN-based Actor-Critic network. A shared
  `CommonNetwork` (conv blocks + FC) feeds separate `PolicyNetwork` (softmax
  over 4 moves) and `ValueNetwork` heads.
- **`PPO_structure.py`** — the PPO algorithm: GAE advantage estimation,
  clipped surrogate loss, separate actor/critic optimizers with learning-rate
  decay, and the behavior-cloning `imitate()` pretraining step.
- **`IL_expert_alternate.py`** — generates expert demonstrations (pre-solved
  routes) used for the behavior-cloning warm start.
- **`BC_train.py`** — behavior-cloning pretraining loop using the expert
  demonstrations.
- **`PPO_train.py`** / **`PPO_test.py`** — main PPO training loop and
  evaluation/rollout script.

## Results

Trained with PyTorch + CUDA (RTX 3070). PPO (v3) was the only version that
scaled to a 20x20 grid with multiple nets:

- Q-table: works at 5x5 with 1 net, fails once state space grows (dimension explosion)
- DQN: handles 5x5 with a couple of nets, degrades sharply at 20x20
- PPO + CNN + behavior cloning: routes up to 5 nets on 20x20 with no short violations

## Full report

- [`docs/以強化學習為框架，改善實體設計的繞線問題.pdf`](./docs/以強化學習為框架，改善實體設計的繞線問題.pdf) — full written report (problem background, related work, all three RIRL-router versions, results, limitations, future work)
- [`docs/專題展當天口試PPT.pptx`](./docs/專題展當天口試PPT.pptx) — final defense presentation slides

## Limitations & future work

The learned router doesn't guarantee the most efficient path, and model
capacity is limited by available compute (the report suggests adding an RNN to
capture sequential/temporal relationships as one direction for improvement).
Other noted directions: continuous-space routing, adapting to more complex
design rules, multi-task learning, and eventually real PCB design application.

## Team

Three-person team.  
Advisor: 鄭維凱

## Running

```bash
pip install -r requirements.txt
python PPO_train.py   # saves RL_agent_a.pt
python PPO_test.py    # loads RL_agent_a.pt
```

Trained weights are not included, so train before testing.
