import datetime
import pickle
import time

import numpy as np
from mindspore import nn


def stack_data(data, num_shifts, len_time):
    nd = data.ndim
    if nd > 1:
        n = data.shape[1]
    else:
        data = (np.asmatrix(data)).getT()
        n = 1
    num_traj = int(data.shape[0] / len_time)
    new_len_time = len_time - num_shifts
    data_tensor = np.zeros([num_shifts + 1, num_traj * new_len_time, n], dtype=np.float32)

    for j in range(num_shifts + 1):
        for count in range(num_traj):
            data_tensor_range = np.arange(count * new_len_time, new_len_time + count * new_len_time)
            data_tensor[j, data_tensor_range, :] = data[count * len_time + j: count * len_time + j + new_len_time, :]

    return data_tensor


def choose_optimizer(params, trainable_params):
    learning_rate = params['learning_rate']
    opt_alg = params['opt_alg']

    if opt_alg == 'adam':
        return nn.Adam(params=trainable_params, learning_rate=learning_rate)
    if opt_alg == 'adadelta':
        kwargs = {'params': trainable_params, 'learning_rate': learning_rate}
        if params['decay_rate'] > 0:
            kwargs['rho'] = params['decay_rate']
        return nn.Adadelta(**kwargs)
    if opt_alg == 'adagrad':
        return nn.Adagrad(params=trainable_params, learning_rate=learning_rate)
    if opt_alg == 'ftrl':
        return nn.FTRL(params=trainable_params, learning_rate=learning_rate)
    if opt_alg == 'RMS':
        kwargs = {'params': trainable_params, 'learning_rate': learning_rate}
        if params['decay_rate'] > 0:
            kwargs['decay'] = params['decay_rate']
        return nn.RMSProp(**kwargs)

    raise ValueError(
        "MindSpore version supports opt_alg values adam, adadelta, adagrad, ftrl, and RMS; got %s" % opt_alg)


def check_progress(start, best_error, params):
    finished = 0
    save_now = 0
    current_time = time.time()

    checks = [
        ('been5min', 5 * 60, 'min_5min', 'too slowly improving in first 5 min', 0),
        ('been20min', 20 * 60, 'min_20min', 'too slowly improving in first 20 min', 0),
        ('been40min', 40 * 60, 'min_40min', 'too slowly improving in first 40 min', 0),
        ('been1hr', 60 * 60, 'min_1hr', 'too slowly improving in first hour', 1),
        ('been2hr', 2 * 60 * 60, 'min_2hr', 'too slowly improving in first two hours', 1),
        ('been3hr', 3 * 60 * 60, 'min_3hr', 'too slowly improving in first three hours', 1),
        ('been4hr', 4 * 60 * 60, 'min_4hr', 'too slowly improving in first four hours', 1),
    ]

    for flag, elapsed, threshold, stop_condition, should_save in checks:
        if (not params[flag]) and current_time - start > elapsed:
            if best_error > params[threshold]:
                print("%s: err %.15f" % (stop_condition, best_error))
                params['stop_condition'] = stop_condition
                return 1, 0
            print("%s reached, err = %.15f < %.15f" % (flag, best_error, params[threshold]))
            params[flag] = best_error
            save_now = max(save_now, should_save)

    if not params['beenHalf']:
        if current_time - start > params['max_time'] / 2:
            if best_error > params['min_halfway']:
                print("too slowly improving 1/2 of way in: val err %.15f" % best_error)
                params['stop_condition'] = 'too slowly improving halfway in'
                return 1, save_now
            print("Halfway through time, err = %.15f < %.15f" % (best_error, params['min_halfway']))
            params['beenHalf'] = best_error

    if current_time - start > params['max_time']:
        params['stop_condition'] = 'past max time'
        finished = 1

    return finished, save_now


def save_files(model, csv_path, train_val_error, params):
    np.savetxt(csv_path, train_val_error, delimiter=',')

    for key, value in model.weights.items():
        np.savetxt(csv_path.replace('error', key), np.asarray(value.asnumpy()), delimiter=',')
    for key, value in model.biases.items():
        np.savetxt(csv_path.replace('error', key), np.asarray(value.asnumpy()), delimiter=',')

    params['minTrain'] = np.min(train_val_error[:, 0])
    params['minTest'] = np.min(train_val_error[:, 1])
    params['minRegTrain'] = np.min(train_val_error[:, 2])
    params['minRegTest'] = np.min(train_val_error[:, 3])
    print("min train: %.12f, min val: %.12f, min reg. train: %.12f, min reg. val: %.12f" % (
        params['minTrain'], params['minTest'], params['minRegTrain'], params['minRegTest']))
    save_params(params)


def save_params(params):
    with open(params['model_path'].replace('ckpt', 'pkl'), 'wb') as f:
        pickle.dump(params, f, pickle.HIGHEST_PROTOCOL)


def set_defaults(params):
    for key in ['data_name', 'len_time', 'data_train_len', 'delta_t', 'widths',
                'hidden_widths_omega', 'num_evals', 'num_real', 'num_complex_pairs']:
        if key not in params:
            raise KeyError("Error, must give %s as input to main" % key)

    if 'folder_name' not in params:
        print("setting default: using folder named 'results'")
        params['folder_name'] = 'results'
    if 'exp_suffix' not in params:
        print("setting default name of experiment")
        params['exp_suffix'] = '_' + datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    if 'model_path' not in params:
        print("setting default path for model")
        exp_name = params['data_name'] + params['exp_suffix']
        params['model_path'] = "./%s/%s_model.ckpt" % (params['folder_name'], exp_name)

    print(params['widths'])
    params['widths_omega_complex'] = [1, ] + params['hidden_widths_omega'] + [2, ]
    params['widths_omega_real'] = [1, ] + params['hidden_widths_omega'] + [1, ]
    print(params['widths_omega_complex'])
    print(params['widths_omega_real'])

    if 'act_type' not in params:
        print("setting default: activation function is ReLU")
        params['act_type'] = 'relu'
    if params['num_evals'] != (2 * params['num_complex_pairs'] + params['num_real']):
        raise ValueError("Error, num_evals must equal 2*num_compex_pairs + num_real")
    params['d'] = len(params['widths'])

    if 'seed' not in params:
        random_seed = np.random.randint(2 ** 30)
        print("setting default: choosing random seed of %d and saving to params" % random_seed)
        params['seed'] = random_seed
    if 'dist_weights' not in params:
        print("setting default: distribution for weights on main net is tn (truncated normal)")
        params['dist_weights'] = 'tn'
    if 'dist_weights_omega' not in params:
        print("setting default: distribution for weights on auxiliary net is tn (truncated normal)")
        params['dist_weights_omega'] = 'tn'
    if 'dist_biases' not in params:
        print("setting default: biases in main net will be init. to default number")
        params['dist_biases'] = 0
    if 'dist_biases_omega' not in params:
        print("setting default: biases in auxiliary net will be init. to default number")
        params['dist_biases_omega'] = 0
    if 'scale' not in params:
        print("setting default: scale for weights in main net is 0.1 (applies to tn distribution)")
        params['scale'] = 0.1
    if 'scale_omega' not in params:
        print("setting default: scale for weights in omega net is 0.1 (applies to tn distribution)")
        params['scale_omega'] = 0.1

    if isinstance(params['dist_weights'], str):
        params['dist_weights'] = [params['dist_weights']] * (len(params['widths']) - 1)
    if isinstance(params['dist_biases'], int):
        params['dist_biases'] = [params['dist_biases']] * (len(params['widths']) - 1)
    if isinstance(params['dist_weights_omega'], str):
        params['dist_weights_omega'] = [params['dist_weights_omega']] * (len(params['widths_omega_real']) - 1)
    if isinstance(params['dist_biases_omega'], int):
        params['dist_biases_omega'] = [params['dist_biases_omega']] * (len(params['widths_omega_real']) - 1)

    if 'auto_first' not in params:
        params['auto_first'] = 0
    if 'relative_loss' not in params:
        print("setting default: loss is not relative")
        params['relative_loss'] = 0
    if 'num_shifts' not in params:
        params['num_shifts'] = 0
    if 'num_shifts_middle' not in params:
        params['num_shifts_middle'] = 0
    if 'shifts' not in params:
        print("setting default: penalty on all shifts from 1 to num_shifts")
        params['shifts'] = list(range(1, params['num_shifts'] + 1))
    if 'shifts_middle' not in params:
        print("setting default: penalty on all middle shifts from 1 to num_shifts_middle")
        params['shifts_middle'] = list(range(1, params['num_shifts_middle'] + 1))
    params['shifts'] = [int(shift) for shift in params['shifts']]
    params['shifts_middle'] = [int(shift) for shift in params['shifts_middle']]
    params['num_shifts'] = len(params['shifts'])
    params['num_shifts_middle'] = len(params['shifts_middle'])

    defaults = {
        'recon_lam': 1.0,
        'mid_shift_lam': 1.0,
        'L1_lam': .00001,
        'L2_lam': 0.0,
        'Linf_lam': 0.0,
        'num_passes_per_file': 1000,
        'num_steps_per_batch': 1,
        'num_steps_per_file_pass': 1000000,
        'learning_rate': .003,
        'opt_alg': 'adam',
        'decay_rate': 0,
        'batch_size': 0,
        'max_time': 6 * 60 * 60,
        'min_5min': 10 ** (-2),
        'min_20min': 10 ** (-3),
        'min_40min': 10 ** (-4),
        'min_1hr': 10 ** (-5),
        'min_2hr': 10 ** (-5.25),
        'min_3hr': 10 ** (-5.5),
        'min_4hr': 10 ** (-5.75),
        'min_halfway': 10 ** (-4),
    }
    for key, value in defaults.items():
        if key not in params:
            params[key] = value

    params['been5min'] = 0
    params['been20min'] = 0
    params['been40min'] = 0
    params['been1hr'] = 0
    params['been2hr'] = 0
    params['been3hr'] = 0
    params['been4hr'] = 0
    params['beenHalf'] = 0


def num_shifts_in_stack(params):
    max_shifts_to_stack = 1
    if params['num_shifts']:
        max_shifts_to_stack = max(max_shifts_to_stack, max(params['shifts']))
    if params['num_shifts_middle']:
        max_shifts_to_stack = max(max_shifts_to_stack, max(params['shifts_middle']))
    return max_shifts_to_stack
