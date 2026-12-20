# Reinforcement Learning for Antibiotic Selection in *Pseudomonas aeruginosa*

A Q-learning agent chooses which antipseudomonal drug to give at each step, while the
bacterium accumulates resistance under the pressure of whatever it was just given. The
question the project asks is whether an adaptive drug sequence beats any fixed choice.

> Developed as a course project for *Reinforcement Learning*, Hacettepe University,
> Institute of Informatics (2026).

---

## The model

**State.** Four resistance mechanisms, each on or off: carbapenemase production, MexA
efflux upregulation, OprD porin loss, and a class 1 integron. That is 16 genotypes.
Treatment starts from the fully susceptible one.

**Actions.** Imipenem (IMI), meropenem (MEM), amikacin (AK), ciprofloxacin (CIP).

**Reward.** The negative MIC of the chosen drug against the current genotype. Each active
mechanism multiplies the MIC of the drugs it defeats — carbapenemase raises the carbapenem
MIC sixteenfold, an integron does the same to amikacin and ciprofloxacin, and so on. A
multiplicative noise factor between 0.9 and 1.1 stands in for measurement variability.

**Transitions.** After each dose, every mechanism that is still off may switch on, with a
probability that depends on the drug. Carbapenems mostly select for carbapenemase and OprD
loss; amikacin and ciprofloxacin mostly select for integrons and efflux. Resistance is
never lost once gained.

**Episode end.** After 20 steps, or as soon as three mechanisms are active.

---

## Results

Five training seeds, 3000 episodes each, then 50 evaluation episodes per policy. The
spread shown is across seeds.

| Policy | Mean total reward | Mean steps | Episodes ending resistant |
|---|---|---|---|
| **Q-learning (greedy)** | **−8.0 ± 0.6** | 5.4 | 100% |
| Random | −81.5 ± 26.8 | 6.8 | 100% |
| Always CIP | −96.0 ± 12.4 | 10.0 | 84% |
| Always AK | −157.0 ± 14.5 | 9.6 | 89% |
| Always MEM | −309.6 ± 52.6 | 7.2 | 97% |
| Always IMI | −314.6 ± 84.1 | 6.9 | 99% |

![Learning curve and policy comparison](figures/results.png)

The learned policy costs about a tenth of what random selection costs, and about a twelfth
of always reaching for a carbapenem. It is also far steadier: the spread across evaluation
episodes within a seed averages 7.0 for Q-learning against 111.9 for random, so the gain is
not one lucky run.

**What the agent does not do is prevent resistance.** Every Q-learning episode still ends
with three mechanisms active, and it gets there in 5.4 steps rather than the 6.8 of random
selection. The reward only ever counts MIC, so the policy learns to pay less along the way,
not to keep the bacterium susceptible for longer. Always giving ciprofloxacin, the worst
policy by reward but the one that keeps episodes going for 10 steps, makes the trade-off
visible. Reading the result as a treatment strategy would mean reading it against a reward
function that was never asked to delay resistance.

**The learned policy** starts with a carbapenem on the susceptible genotype and switches to
ciprofloxacin once carbapenemase appears. Only 11 of the 16 states are ever decided in:
from a susceptible start, an episode ends the moment the third mechanism switches on, so the
five states with three or more active mechanisms are terminal and their table entries are
never used.

---

## Installation

```bash
git clone https://github.com/elshan-mahmoudi/rl-antibiotic-regimens.git
cd rl-antibiotic-regimens
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No dataset and no GPU: the environment is simulated and the whole experiment runs in about
a minute on a laptop.

---

## Usage

```bash
# Five seeds, 3000 episodes each, all baselines
python src/pseudomonas_rl.py

# A quicker look
python src/pseudomonas_rl.py --seeds 2 --episodes 1000

# Redraw the figure from outputs/
python src/make_figures.py
```

`outputs/results.json` holds the per-seed numbers, the summary, and the greedy policy table.
Every run is seeded, so repeating a command reproduces its numbers exactly.

---

## Limitations

- The MIC multipliers and induction probabilities are plausible orders of magnitude, not
  measured values. The ranking of policies is a property of this parameterisation.
- Resistance is irreversible, so there is no fitness cost to carrying a mechanism and no
  window in which withdrawing a drug lets susceptibility return. Collateral sensitivity,
  which is what makes drug cycling interesting in the literature, cannot appear here.
- Reward counts MIC alone — not time to resistance, not toxicity, not cost.
- The agent sees the genotype exactly. This is a fully observable MDP, not the partially
  observable problem a clinician faces.
- Single-step treatment, one bacterial population, no pharmacokinetics.

---

## License

MIT — see [LICENSE](LICENSE).
