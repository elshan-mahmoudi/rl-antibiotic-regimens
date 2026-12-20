"""
Q-learning for antibiotic selection against Pseudomonas aeruginosa.

The bacterium is a 4-bit genotype over four resistance mechanisms; an action is one of
four antipseudomonal drugs; the reward is the negative MIC of the drug given the current
genotype. Drug pressure then probabilistically switches on further mechanisms.

Every source of randomness runs off one seeded generator, so a run is reproducible.
"""
import argparse
import json
import os
from dataclasses import dataclass, asdict

import numpy as np

MECHANISMS = ("carbapenemase", "mexA_efflux", "oprD_loss", "class1_integron")
ANTIBIOTICS = ("IMI", "MEM", "AK", "CIP")

# Baseline MIC of each drug against the fully susceptible genotype (mg/L).
BASE_MIC = {"IMI": 1.0, "MEM": 1.0, "AK": 0.5, "CIP": 0.25}

# Fold increase in MIC contributed by each mechanism, per drug.
MIC_MULTIPLIERS = {
    "IMI": {"carbapenemase": 16, "oprD_loss": 8, "mexA_efflux": 4},
    "MEM": {"carbapenemase": 16, "oprD_loss": 8, "mexA_efflux": 4},
    "AK": {"class1_integron": 16, "mexA_efflux": 4},
    "CIP": {"class1_integron": 16, "mexA_efflux": 4},
}

# Per-step probability that a drug switches on a mechanism that is still off.
INDUCTION_PROB = {
    "IMI": {"carbapenemase": 0.25, "mexA_efflux": 0.15, "oprD_loss": 0.25,
            "class1_integron": 0.05},
    "MEM": {"carbapenemase": 0.25, "mexA_efflux": 0.15, "oprD_loss": 0.25,
            "class1_integron": 0.05},
    "AK": {"carbapenemase": 0.05, "mexA_efflux": 0.25, "oprD_loss": 0.05,
           "class1_integron": 0.30},
    "CIP": {"carbapenemase": 0.05, "mexA_efflux": 0.30, "oprD_loss": 0.05,
            "class1_integron": 0.30},
}

MIC_NOISE = (0.9, 1.1)      # multiplicative measurement noise
RESISTANT_THRESHOLD = 3     # episode ends once this many mechanisms are active


class PseudomonasEnv:
    """A 16-state MDP over the four resistance mechanisms."""

    def __init__(self, rng: np.random.Generator, max_steps: int = 20):
        self.rng = rng
        self.max_steps = max_steps
        self.num_states = 2 ** len(MECHANISMS)
        self.num_actions = len(ANTIBIOTICS)
        self.state = 0
        self.steps = 0

    @staticmethod
    def decode(state: int) -> dict:
        return {m: (state >> i) & 1 for i, m in enumerate(MECHANISMS)}

    @staticmethod
    def encode(active: dict) -> int:
        return sum((int(active[m]) & 1) << i for i, m in enumerate(MECHANISMS))

    @staticmethod
    def describe(state: int) -> str:
        on = [m for m, v in PseudomonasEnv.decode(state).items() if v]
        return "+".join(on) if on else "susceptible"

    def mic(self, state: int, action: int) -> float:
        drug = ANTIBIOTICS[action]
        active = self.decode(state)
        value = BASE_MIC[drug]
        for mech, fold in MIC_MULTIPLIERS[drug].items():
            if active[mech]:
                value *= fold
        return value * float(self.rng.uniform(*MIC_NOISE))

    def evolve(self, state: int, action: int) -> int:
        drug = ANTIBIOTICS[action]
        active = self.decode(state)
        for mech, prob in INDUCTION_PROB[drug].items():
            if not active[mech] and self.rng.random() < prob:
                active[mech] = 1
        return self.encode(active)

    def reset(self) -> int:
        self.state = 0
        self.steps = 0
        return self.state

    def step(self, action: int):
        mic = self.mic(self.state, action)
        reward = -mic
        self.state = self.evolve(self.state, action)
        self.steps += 1

        n_active = sum(self.decode(self.state).values())
        done = self.steps >= self.max_steps or n_active >= RESISTANT_THRESHOLD
        info = {"drug": ANTIBIOTICS[action], "mic": mic,
                "state": self.describe(self.state), "n_active": n_active}
        return self.state, reward, done, info


class QLearningAgent:
    def __init__(self, num_states, num_actions, rng, alpha=0.1, gamma=0.95,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.Q = np.zeros((num_states, num_actions))
        self.rng = rng
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.num_actions = num_actions

    def greedy(self, state: int) -> int:
        """Argmax with ties broken at random, so an all-zero row is not always action 0."""
        row = self.Q[state]
        best = np.flatnonzero(row == row.max())
        return int(best[0]) if len(best) == 1 else int(self.rng.choice(best))

    def act(self, state: int) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))
        return self.greedy(state)

    def update(self, s, a, r, s_next):
        td_target = r + self.gamma * self.Q[s_next].max()
        self.Q[s, a] += self.alpha * (td_target - self.Q[s, a])

    def decay(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train(seed: int, episodes: int, max_steps: int, verbose: bool = True):
    rng = np.random.default_rng(seed)
    env = PseudomonasEnv(rng, max_steps=max_steps)
    agent = QLearningAgent(env.num_states, env.num_actions, rng)

    history = []
    for ep in range(1, episodes + 1):
        s, done, total = env.reset(), False, 0.0
        while not done:
            a = agent.act(s)
            s_next, r, done, _ = env.step(a)
            agent.update(s, a, r, s_next)
            total += r
            s = s_next
        agent.decay()
        history.append(total)
        if verbose and ep % 500 == 0:
            print(f"  episode {ep:5d}  mean reward (last 100) = "
                  f"{np.mean(history[-100:]):8.3f}  epsilon = {agent.epsilon:.3f}")
    return env, agent, history


def evaluate(env, policy, episodes: int):
    rewards, lengths, ended_resistant = [], [], 0
    for _ in range(episodes):
        s, done, total, steps = env.reset(), False, 0.0, 0
        while not done:
            s, r, done, info = env.step(policy(s))
            total += r
            steps += 1
        rewards.append(total)
        lengths.append(steps)
        ended_resistant += info["n_active"] >= RESISTANT_THRESHOLD
    return {"mean_reward": float(np.mean(rewards)), "std_reward": float(np.std(rewards)),
            "mean_steps": float(np.mean(lengths)),
            "share_ending_resistant": ended_resistant / episodes}


def policy_table(agent) -> dict:
    return {PseudomonasEnv.describe(s): ANTIBIOTICS[agent.greedy(s)]
            for s in range(agent.Q.shape[0])}


@dataclass
class CFG:
    episodes: int = 3000
    eval_episodes: int = 50
    max_steps: int = 20
    seeds: int = 5
    out_dir: str = "outputs"
    fig_dir: str = "figures"


def main():
    ap = argparse.ArgumentParser()
    for field, value in asdict(CFG()).items():
        ap.add_argument(f"--{field}", type=type(value), default=value)
    cfg = CFG(**vars(ap.parse_args()))
    os.makedirs(cfg.out_dir, exist_ok=True)
    os.makedirs(cfg.fig_dir, exist_ok=True)

    per_seed, curves, policies = [], [], []
    for seed in range(cfg.seeds):
        print(f"\nseed {seed}")
        env, agent, history = train(seed, cfg.episodes, cfg.max_steps)
        curves.append(history)
        policies.append(policy_table(agent))

        rng_eval = np.random.default_rng(10_000 + seed)
        env.rng = rng_eval
        agent.rng = rng_eval

        row = {"seed": seed,
               "q_learning": evaluate(env, agent.greedy, cfg.eval_episodes),
               "random": evaluate(env, lambda s: int(rng_eval.integers(len(ANTIBIOTICS))),
                                  cfg.eval_episodes)}
        for i, drug in enumerate(ANTIBIOTICS):
            row[f"always_{drug}"] = evaluate(env, (lambda k: lambda s: k)(i),
                                             cfg.eval_episodes)
        per_seed.append(row)
        print(f"  Q-learning {row['q_learning']['mean_reward']:8.3f}   "
              f"random {row['random']['mean_reward']:8.3f}")

    names = [k for k in per_seed[0] if k != "seed"]
    summary = {}
    for name in names:
        rewards = [r[name]["mean_reward"] for r in per_seed]
        summary[name] = {
            "mean_reward": float(np.mean(rewards)),
            "std_across_seeds": float(np.std(rewards)),
            "mean_within_seed_std": float(np.mean([r[name]["std_reward"] for r in per_seed])),
            "mean_steps": float(np.mean([r[name]["mean_steps"] for r in per_seed])),
            "share_ending_resistant": float(
                np.mean([r[name]["share_ending_resistant"] for r in per_seed])),
        }

    print(f"\n=== {cfg.eval_episodes} evaluation episodes, {cfg.seeds} seeds ===")
    print(f"{'policy':16s} {'reward':>10s} {'+/- seeds':>10s} {'steps':>7s} {'resistant':>10s}")
    for name, v in sorted(summary.items(), key=lambda kv: -kv[1]["mean_reward"]):
        print(f"{name:16s} {v['mean_reward']:10.3f} {v['std_across_seeds']:10.3f} "
              f"{v['mean_steps']:7.2f} {v['share_ending_resistant']*100:9.0f}%")

    with open(os.path.join(cfg.out_dir, "results.json"), "w") as fh:
        json.dump({"config": asdict(cfg), "per_seed": per_seed,
                   "summary": summary, "greedy_policy_seed0": policies[0]}, fh, indent=2)

    np.save(os.path.join(cfg.out_dir, "learning_curves.npy"), np.array(curves))
    print(f"\nwrote {cfg.out_dir}/results.json and {cfg.out_dir}/learning_curves.npy")


if __name__ == "__main__":
    main()
