1. Create conda env with rlcard, torch, numpy, pandas, tdqm, matplotlib
2. Examine run_sweep.py, set number of workers
3. Modify build_sweep() to set target sweep hyperparameters
4. Network definitions are in qf1.py and qf2.py
5.Training function defined as train_and_eval() in utils.py

run_sweep.py --> worker() - > train_and_eval()