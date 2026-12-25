# Action-Delay Robustness in Deep Q-Networks: A CartPole Study

## 1. Project Overview

This project investigates the robustness of Deep Q-Networks (DQN) to action execution delays in the CartPole-v1 environment.

The main objective is to investigate whether training an agent with different action-delay distributions can improve its ability to maintain performance under delayed actions, particularly when evaluated under delay conditions that were not encountered during training.

The project builds upon the DQN implementation provided by CleanRL and extends it with custom action-delay mechanisms and delay-aware observation methods.

**Coursework:** Application and Scientific Reporting of RL Methods to Real-World Problems (2026–27)

**Online repository:** [INSERT PUBLIC GITHUB REPOSITORY URL]

**Submission commit:** [INSERT FINAL GIT COMMIT HASH]

---

## 2. Research Questions

This study addresses three main research questions:

1. How do action execution delays affect the performance of a conventional DQN agent?
2. Does training with different action-delay distributions improve robustness to delayed actions?
3. How well do delay-aware agents generalise to previously unseen action-delay conditions?

The experiments compare a conventional DQN baseline with three delay-aware training strategies: Fixed, Narrow and Wide.

---

## 3. Source Paper and Original Repository

The DQN implementation is based on CleanRL.

**Original repository:**

https://github.com/vwxyzjn/cleanrl

**Source commit:**

`fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`

**Source paper:**

Huang, S., Dossa, R. F. J., Ye, C., Braga, J., Chakraborty, D., Mehta, K., & Araújo, J. G. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms. *Journal of Machine Learning Research*, 23(274), 1–18.

The exact repository URL and source commit are also recorded in:

- `source_repository.txt`
- `source_commit.txt`

The original CleanRL source code is retained for attribution and reproducibility.

---

## 4. Original Code and Project Contributions

### 4.1 Inherited Code

The project uses the following components from CleanRL:

- DQN network implementation.
- Q-network architecture.
- Replay buffer implementation.
- General DQN training structure.

The original DQN network uses a multilayer perceptron with two hidden layers of 120 and 84 units, respectively.

The replay buffer implementation in `cleanrl/cleanrl_utils/buffers.py` retains its original attribution to Stable-Baselines3, from which parts of the code were adapted.

Stable-Baselines3 is acknowledged as an upstream code source; it is not directly used as a separate framework dependency in this project.

### 4.2 Original Contributions

The project-specific contributions include:

- Implementation of action execution delays.
- Development of the action-delay environment wrapper.
- Implementation of delay-aware observations and action-history mechanisms.
- Design of fixed, narrow and wide delay distributions.
- Implementation of experimental training and evaluation procedures.
- Evaluation under both previously encountered and unseen delay conditions.
- Multi-seed experimental comparisons.
- Statistical analysis and visualisation of the experimental results.

The custom implementations are primarily located in:

- `src/action_delay.py`
- `src/delay_aware.py`

The experimental scripts are located in `scripts/`.

---

## 5. Experimental Design

Four experimental conditions are investigated.

| Experimental group | Training delay distribution | Number of seeds |
|---|---|---:|
| Original | Conventional DQN without delay-aware training | 10 |
| Fixed | 3 steps, probability 1.0 | 10 |
| Narrow | 2, 3, 4 steps | 10 |
| Wide | 1, 3, 5 steps | 10 |

The Narrow and Wide distributions use probabilities of 0.25, 0.50 and 0.25, respectively.

A total of 40 formal models were trained using seeds 11–20 for each experimental condition.

### 5.1 Delay Distributions

The delay distributions are defined as follows:

**Fixed:**

- Delay: 3 steps.
- Probability: 1.0.

**Narrow:**

- Delay: 2 steps, probability 0.25.
- Delay: 3 steps, probability 0.50.
- Delay: 4 steps, probability 0.25.

**Wide:**

- Delay: 1 step, probability 0.25.
- Delay: 3 steps, probability 0.50.
- Delay: 5 steps, probability 0.25.

The maximum supported action delay is 8 steps.

### 5.2 Evaluation Conditions

All four groups are evaluated under delay conditions ranging from 0 to 8 steps.

For the CartPole environment, each step corresponds to approximately 20 ms.

Therefore, the evaluation conditions cover:

0, 20, 40, 60, 80, 100, 120, 140 and 160 ms.

The delay conditions of 120, 140 and 160 ms are treated as unseen conditions for the delay-aware training distributions.

Each training seed is evaluated using 100 episodes per evaluation delay condition.

The formal evaluation includes:

- 27,000 episodes for the Fixed, Narrow and Wide groups.
- 9,000 episodes for the Original group.

This gives 36,000 formal evaluation episodes in total.

---

## 6. Training Hyperparameters

The common DQN training parameters are:

| Parameter | Value |
|---|---:|
| Environment | CartPole-v1 |
| Total training timesteps | 500,000 |
| Learning rate | 0.00025 |
| Number of parallel environments | 1 |
| Replay buffer size | 10,000 |
| Discount factor (gamma) | 0.99 |
| Target network update rate (tau) | 1.0 |
| Target network update frequency | 500 |
| Batch size | 128 |
| Initial exploration epsilon | 1.0 |
| Final exploration epsilon | 0.05 |
| Exploration fraction | 0.5 |
| Learning starts | 10,000 |
| Training frequency | 10 |
| Maximum supported delay | 8 steps |
| Training seeds | 11–20 |

The same common DQN hyperparameters are used across the four formal experimental groups.

The principal difference between the delay-aware groups is their training delay distribution.

The full per-run configurations are provided in `configs/formal/`.

Pilot configurations are retained separately in `configs/pilot/`.

---

## 7. Environment and Software Requirements

### 7.1 Environment

The experiments use Gymnasium's CartPole-v1 environment.

No external dataset is required.

The environment is created programmatically using Gymnasium, and the action-delay mechanisms are implemented through custom environment wrappers.

Gymnasium documentation:

https://gymnasium.farama.org/

### 7.2 Software Environment

The project was developed and tested using:

| Component | Version |
|---|---|
| Python | 3.10.22 |
| PyTorch | 2.4.1 |
| Gymnasium | 0.29.1 |
| NumPy | 1.26.4 |
| Pandas | 2.3.3 |
| SciPy | 1.15.3 |
| Matplotlib | 3.10.9 |
| TensorBoard | 2.22.0 |
| Tyro | 1.0.17 |
| pytest | 9.2.0 |

The complete package list and pinned versions are recorded in `requirements.txt`.

### 7.3 Installation

Create and activate the Conda environment:

```bash
conda create -n rl_coursework python=3.10.22
conda activate rl_coursework
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

Install pytest for running the unit tests:

```bash
python -m pip install pytest==9.2.0
```

Check the installed dependencies:

```bash
python -m pip check
```

---

## 8. Hardware and Expected Runtime

The experiments were conducted on the following hardware:

| Component | Specification |
|---|---|
| Computer | MacBook Pro |
| Processor | Apple M1 |
| CPU cores | 8 cores |
| Core configuration | 4 performance + 4 efficiency cores |
| RAM | 8 GB |
| Operating system | macOS |
| Training device | CPU |

CUDA was unavailable and the experiments were run using CPU-based PyTorch.

The measured mean training durations for the 30 formal delay-aware runs were:

| Group | Mean training time per run |
|---|---:|
| Fixed | 93.42 seconds |
| Narrow | 96.41 seconds |
| Wide | 96.42 seconds |

The 30 delay-aware formal runs therefore required approximately 47.7 minutes in total.

The Original group training and evaluation procedures require additional time.

Actual execution time may vary depending on hardware and system load.

---

## 9. Repository Structure

The supplementary project is organised as follows:

```text
RL_Coursework_GitHub/
│
├── README.md
├── requirements.txt
├── source_repository.txt
├── source_commit.txt
│
├── cleanrl/
│   ├── cleanrl/
│   │   └── dqn.py
│   ├── cleanrl_utils/
│   │   ├── __init__.py
│   │   └── buffers.py
│   ├── LICENSE
│   └── runs/
│
├── src/
│   ├── action_delay.py
│   └── delay_aware.py
│
├── configs/
│   ├── formal/
│   │   ├── original/
│   │   ├── fixed/
│   │   ├── narrow/
│   │   └── wide/
│   └── pilot/
│
├── scripts/
│   ├── train_original.py
│   ├── train_delay.py
│   ├── evaluate_baseline.py
│   ├── evaluate_delay.py
│   ├── evaluate_delay_aware.py
│   ├── evaluate_main.py
│   ├── evaluate_original.py
│   ├── analyse_baseline.py
│   └── analyse_final.py
│
├── tests/
│   ├── test_action_delay.py
│   └── test_delay_aware.py
│
├── results/
│   ├── raw/
│   └── processed/
│
└── figures/
```

The `cleanrl/runs/` directory is used for training outputs and model run metadata. Model checkpoints are distributed separately as described in Section 10.

---

## 10. Model Checkpoints and Experimental Files

To keep the supplementary submission compact, trained model checkpoints are stored separately from the supplementary ZIP file.

**Model checkpoint download:**

[INSERT PUBLIC GOOGLE DRIVE OR ONEDRIVE DOWNLOAD LINK]

The downloadable archive should preserve the original run-directory structure so that the evaluation scripts can locate the required models and run metadata.

After downloading and extracting the archive, restore the run directories under:

```text
cleanrl/runs/
```

The archive should include the 40 formal model checkpoints and the corresponding run metadata required by the evaluation scripts.

The formal model configurations are also provided separately in `configs/formal/`.

The raw evaluation data and training logs are included in `results/raw/`.

No external dataset download is required because CartPole-v1 is generated by Gymnasium.

---

## 11. Reproducing the Experiments

All training commands should be executed from the project root unless otherwise specified.

### 11.1 Original DQN Baseline

The Original group uses the conventional DQN implementation without delay-aware training.

Run:

```bash
cd cleanrl

for seed in $(seq 11 20)
do
    python ../scripts/train_original.py \
        --exp-name main_original \
        --seed "$seed" \
        --no-cuda \
        --total-timesteps 500000 \
        --learning-rate 0.00025 \
        --num-envs 1 \
        --buffer-size 10000 \
        --gamma 0.99 \
        --tau 1.0 \
        --target-network-frequency 500 \
        --batch-size 128 \
        --start-e 1.0 \
        --end-e 0.05 \
        --exploration-fraction 0.5 \
        --learning-starts 10000 \
        --train-frequency 10 \
        --save-model
done

cd ..
```

### 11.2 Delay-Aware Training

The Fixed, Narrow and Wide experimental groups use the delay-aware training implementation.

Run:

```bash
cd cleanrl

for group in fixed narrow wide
do
    for seed in $(seq 11 20)
    do
        python ../scripts/train_delay.py \
            --exp-name "main_${group}" \
            --seed "$seed" \
            --delay-group "$group" \
            --max-delay 8 \
            --no-cuda \
            --total-timesteps 500000 \
            --learning-rate 0.00025 \
            --num-envs 1 \
            --buffer-size 10000 \
            --gamma 0.99 \
            --tau 1.0 \
            --target-network-frequency 500 \
            --batch-size 128 \
            --start-e 1.0 \
            --end-e 0.05 \
            --exploration-fraction 0.5 \
            --learning-starts 10000 \
            --train-frequency 10 \
            --save-model
    done
done

cd ..
```

The above commands generate ten models for each experimental group.

The complete formal experiment consists of 40 models.

The corresponding training outputs are saved under `cleanrl/runs/`.

---

## 12. Evaluation and Regeneration of Results

The evaluation scripts use the trained model checkpoints and generate raw episode-level evaluation data.

### 12.1 Evaluate Delay-Aware Models

From the project root:

```bash
python scripts/evaluate_main.py
```

This evaluates the Fixed, Narrow and Wide groups across the specified action-delay conditions.

The raw evaluation results are saved to:

```text
results/raw/main_evaluation_episodes.csv
```

The script also generates processed training and evaluation summaries.

### 12.2 Evaluate Original DQN Models

Run:

```bash
python scripts/evaluate_original.py
```

The raw evaluation results are saved to:

```text
results/raw/original_evaluation_episodes.csv
```

### 12.3 Statistical Analysis and Figure Generation

After completing both evaluation procedures, run:

```bash
python scripts/analyse_final.py
```

This script generates the final statistical summaries and comparison figures.

The analysis includes:

- Mean episode returns.
- Standard deviations.
- Confidence intervals.
- Success rates.
- Generalisation performance.
- Friedman statistical tests.
- Pairwise Wilcoxon signed-rank tests.
- Holm correction for multiple comparisons.

The processed results are saved in:

```text
results/processed/
```

The generated figures are saved in:

```text
figures/
```

Both PDF and PNG versions are provided.

### 12.4 Baseline and Pilot Analysis

Additional scripts used during preliminary experiments include:

```bash
python scripts/evaluate_baseline.py
python scripts/analyse_baseline.py
python scripts/evaluate_delay.py
python scripts/evaluate_delay_aware.py
```

These scripts are retained to document the preliminary experiments and baseline evaluations.

### 12.5 Unit Tests

The custom action-delay and delay-aware environment implementations can be tested using:

```bash
python -m pytest -v tests/
```

The current test suite contains seven tests covering:

- Resetting the action-delay buffer.
- Three-step action delays.
- Zero-step action delays.
- Action-history observations.
- Observation dimensions.
- Randomised delay distributions.
- Reproducibility under fixed random seeds.

All seven tests passed during the final project checks.

---

## 13. Experimental Results

The formal evaluation contains 36,000 episodes across four experimental groups.

The evaluation covers both previously encountered and unseen delay conditions.

The final generalisation analysis evaluates performance under the unseen delay conditions of 120, 140 and 160 ms.

The final seed-level generalisation results are summarised below.

| Group | Mean return | Standard deviation |
|---|---:|---:|
| Original DQN | 19.15 | 2.10 |
| Fixed | 24.97 | 5.81 |
| Narrow | 87.03 | 58.25 |
| Wide | 156.91 | 75.80 |

The results indicate that the Wide training distribution achieved the highest mean return across the unseen delay conditions.

However, its larger standard deviation also indicates considerable variation across training seeds.

The final processed results and statistical comparisons are available in `results/processed/`.

The corresponding figures are available in `figures/`.

---

## 14. Reproducibility and Expected Outputs

The following files contain the main experimental outputs:

### Raw results

- `results/raw/main_evaluation_episodes.csv`
- `results/raw/original_evaluation_episodes.csv`
- Individual training logs for each formal training seed.
- Preliminary baseline and pilot evaluation files.

### Processed results

- `main_training_summary.csv`
- `main_seed_summary.csv`
- `original_seed_summary.csv`
- `final_seed_summary.csv`
- `final_delay_summary.csv`
- `final_generalisation_by_seed.csv`
- `final_generalisation_summary.csv`
- `final_friedman_tests.csv`
- `final_pairwise_tests.csv`

### Figures

The figures include:

- Baseline learning curves.
- Baseline delay-sensitivity plots.
- Main experimental return comparisons.
- Main experimental success-rate comparisons.
- Generalisation comparisons.
- Statistical comparison plots.

The raw evaluation CSV files allow the reported summary statistics to be checked independently.

---

## 15. Known Limitations

Several limitations should be considered when interpreting the experimental results.

1. The experiments use the simulated CartPole-v1 environment rather than a physical control system.

2. The study focuses on discrete action execution delays and does not model all sources of real-world control-system latency.

3. The experiments use a finite number of training seeds, which may not fully capture all possible variations in training outcomes.

4. Only three delay-aware training distributions are investigated.

5. Generalisation is evaluated over a finite range of unseen delay conditions.

6. The results may not directly generalise to continuous-action environments or more complex reinforcement-learning tasks.

Future work could investigate additional delay distributions, more complex environments and physical control systems.

---

## 16. Generative AI Acknowledgement

Generative AI tools, including ChatGPT, were used as supporting tools during the development of this project.

Their use included assistance with understanding reinforcement-learning concepts, debugging programming errors, suggesting code improvements, interpreting experimental outputs and structuring technical documentation.

All suggestions were reviewed and adapted by the author. The author executed the experiments, checked the outputs, evaluated the results and takes responsibility for the final submitted code, analysis and report.

---

## 17. Collaboration Statement

This project was completed as individual coursework.

No other student or external collaborator contributed to the implementation, experimental design or analysis of the reported results.

---

## 18. References and Licensing

### Deep Q-Networks

Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.

https://doi.org/10.1038/nature14236

### CleanRL

Huang, S., Dossa, R. F. J., Ye, C., Braga, J., Chakraborty, D., Mehta, K., & Araújo, J. G. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms. *Journal of Machine Learning Research*, 23(274), 1–18.

Repository:

https://github.com/vwxyzjn/cleanrl

Source commit:

`fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`

Licence: MIT License.

The original CleanRL licence is retained in `cleanrl/LICENSE`.

### Stable-Baselines3 Attribution

The replay buffer implementation in `cleanrl/cleanrl_utils/buffers.py` contains code adapted from the Stable-Baselines3 project.

Repository:

https://github.com/DLR-RM/stable-baselines3

The original copyright and MIT licence attribution are retained in the source file.

### Final Acknowledgement

All reused software is acknowledged according to its original source and licensing terms.

The original CleanRL implementation provides the foundation of the DQN algorithm, while the action-delay mechanisms, experimental configurations, evaluation procedures and statistical analyses constitute the project-specific contributions.