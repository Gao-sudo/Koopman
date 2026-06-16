import copy
import random as r

import numpy as np

import training


params = {}

params['data_name'] = 'Lorenz'
params['data_train_len'] = 1
params['len_time'] = 101
n = 3
num_initial_conditions = 1500
params['delta_t'] = 0.01
params['folder_name'] = 'exp_lorenz'

params['num_real'] = 1
params['num_complex_pairs'] = 1
params['num_evals'] = 3
k = params['num_evals']

params['dist_weights'] = 'dl'
params['dist_weights_omega'] = 'dl'

params['num_shifts'] = 50
params['num_shifts_middle'] = params['len_time'] - 1
max_shifts = max(params['num_shifts'], params['num_shifts_middle'])
num_examples = num_initial_conditions * (params['len_time'] - max_shifts)
params['recon_lam'] = 0.01
params['Linf_lam'] = 10 ** (-8)
params['L1_lam'] = 0.0
params['auto_first'] = 1

params['num_passes_per_file'] = 300
params['num_steps_per_batch'] = 2
params['learning_rate'] = 10 ** (-3)
params['batch_size'] = 256
steps_to_see_all = num_examples / params['batch_size']
params['num_steps_per_file_pass'] = (int(steps_to_see_all) + 1) * params['num_steps_per_batch']

params['max_time'] = 2 * 60 * 60
params['min_5min'] = 1.0
params['min_20min'] = 0.2
params['min_40min'] = 0.1
params['min_1hr'] = 0.05
params['min_2hr'] = 0.02
params['min_halfway'] = 0.2

for count in range(10):
    w = int(np.random.choice(np.arange(50, 130, 10)))
    params['widths'] = [n, w, w, k, k, w, w, n]
    wo = int(np.random.choice(np.arange(40, 120, 20)))
    params['hidden_widths_omega'] = [wo, wo]
    params['L2_lam'] = 10 ** (-r.randint(9, 12))
    training.main_exp(copy.deepcopy(params))
