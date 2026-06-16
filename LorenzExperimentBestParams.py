import copy

import training


params = {}

# settings related to dataset
params['data_name'] = 'Lorenz'
params['data_train_len'] = 1
params['len_time'] = 101
n = 3
num_initial_conditions = 1500
params['delta_t'] = 0.01

# settings related to saving results
params['folder_name'] = 'exp_lorenz_best'

# settings related to network architecture
params['num_real'] = 1
params['num_complex_pairs'] = 1
params['num_evals'] = 3
k = params['num_evals']
w = 80
params['widths'] = [n, w, w, k, k, w, w, n]
params['hidden_widths_omega'] = [80, 80]

# settings related to initialization
params['dist_weights'] = 'dl'
params['dist_weights_omega'] = 'dl'

# settings related to loss function
params['num_shifts'] = 50
params['num_shifts_middle'] = params['len_time'] - 1
max_shifts = max(params['num_shifts'], params['num_shifts_middle'])
num_examples = num_initial_conditions * (params['len_time'] - max_shifts)
params['recon_lam'] = 0.01
params['Linf_lam'] = 10 ** (-8)
params['L1_lam'] = 0.0
params['L2_lam'] = 10 ** (-10)
params['auto_first'] = 1

# settings related to training
params['num_passes_per_file'] = 300
params['num_steps_per_batch'] = 2
params['learning_rate'] = 10 ** (-3)
params['batch_size'] = 256
steps_to_see_all = num_examples / params['batch_size']
params['num_steps_per_file_pass'] = (int(steps_to_see_all) + 1) * params['num_steps_per_batch']

# settings related to timing
params['max_time'] = 2 * 60 * 60
params['min_5min'] = 1.0
params['min_20min'] = 0.2
params['min_40min'] = 0.1
params['min_1hr'] = 0.05
params['min_2hr'] = 0.02
params['min_3hr'] = 0.01
params['min_4hr'] = 0.005
params['min_halfway'] = 0.2

for count in range(1):
    training.main_exp(copy.deepcopy(params))
