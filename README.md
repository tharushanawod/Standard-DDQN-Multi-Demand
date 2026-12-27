# R3 DDQN on multiple demand scenarios

Standard epsilon-greedy Double DQN from Agent13_R3_MultiDemand.zip, the training archive embedded in Agent13_R3_Parallel_43_44.ipynb.

The 24 base OD files generate ten training days (five volume factors and five spatial shifts), two validation days and two held-out test days. Each shuffled block visits every training day once. See demand_cases.py for the splits. The example uses seed 43. Change --seed to reproduce other seeds.

## Setup

Run commands from this repository root in an isolated Python environment.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests
    python smoke_test.py

The smoke test uses temporary files, a five-evaluation hourly budget, reduced replay settings and a short epsilon schedule. It compares resumed training against an uninterrupted two-episode run. The ordinary training commands below use the full settings.

## Training and evaluation

    python run_r3.py --output results --seed 43 --episodes 500
    python run_r3.py --output results --seed 43 --test

Repeat the training command to automatically resume the matching checkpoint. Use a new output directory for a fresh run. The test command evaluates best and latest weights greedily and writes service plans plus fixed-network comparisons.

## Experiment settings

Edit config.py before a fresh run. The default training budget is 50 exact evaluations per hour including the initial network. The fleet limit is 99 and the coverage target is 95%. Epsilon decays by episode from 1.0 to 0.05 at episode 400. Each eighth executed action triggers a learning attempt after warmup. The episode count is the total, including completed episodes on resume.

The transit_rl package contains the graph model, environment, service simulator, replay and rewards. The data folder includes the road graph, initial routes and hourly demand. Training writes config_snapshot.json, training_history.csv, hourly_records.csv, best_model.pth, latest_model.pth and checkpoint.pth under the run folder. Use checkpoint.pth for resume. The repository excludes generated outputs and learned weights. Keep runs for different settings separate.
