import os
import time

import numpy as np

import mindspore as ms
from mindspore import Tensor, context, nn, ops

import helperfns
import networkarch as net


DTYPE = ms.float32
SQUARE = ops.Square()
ABS = ops.Abs()
REDUCE_MEAN = ops.ReduceMean()
REDUCE_MAX = ops.ReduceMax()
REDUCE_SUM = ops.ReduceSum()


def _scalar(value):
    return float(np.asarray(value.asnumpy()))


def _to_tensor(array):
    return Tensor(np.asarray(array, dtype=np.float32), DTYPE)


def _mse(value):
    return REDUCE_MEAN(REDUCE_MEAN(SQUARE(value), 1))


def _linf(value):
    return REDUCE_MAX(ABS(value))


def define_loss(model, x, params):
    """Compute the unregularized loss components for a batch."""
    denominator_nonzero = Tensor(10 ** (-5), DTYPE)
    one = Tensor(1.0, DTYPE)
    zero = Tensor(0.0, DTYPE)

    y, g_list = model(x)

    x0 = x[0, :, :]
    if params['relative_loss']:
        loss1_denominator = _mse(x0) + denominator_nonzero
    else:
        loss1_denominator = one

    mean_squared_error = _mse(y[0] - x0)
    loss1 = params['recon_lam'] * (mean_squared_error / loss1_denominator)

    loss2 = zero
    if params['num_shifts'] > 0:
        for j in np.arange(params['num_shifts']):
            shift = params['shifts'][j]
            x_shift = x[shift, :, :]
            if params['relative_loss']:
                loss2_denominator = _mse(x_shift) + denominator_nonzero
            else:
                loss2_denominator = one
            loss2 = loss2 + params['recon_lam'] * (_mse(y[j + 1] - x_shift) / loss2_denominator)
        loss2 = loss2 / params['num_shifts']

    loss3 = zero
    count_shifts_middle = 0
    if params['num_shifts_middle'] > 0:
        omegas = model.omega_net_apply(g_list[0])
        next_step = net.varying_multiply(g_list[0], omegas, params['delta_t'],
                                         params['num_real'], params['num_complex_pairs'])
        for j in np.arange(max(params['shifts_middle'])):
            if (j + 1) in params['shifts_middle']:
                target = g_list[count_shifts_middle + 1]
                if params['relative_loss']:
                    loss3_denominator = _mse(target) + denominator_nonzero
                else:
                    loss3_denominator = one
                loss3 = loss3 + params['mid_shift_lam'] * (_mse(next_step - target) / loss3_denominator)
                count_shifts_middle += 1
            omegas = model.omega_net_apply(next_step)
            next_step = net.varying_multiply(next_step, omegas, params['delta_t'],
                                             params['num_real'], params['num_complex_pairs'])

        loss3 = loss3 / params['num_shifts_middle']

    x1 = x[1, :, :]
    if params['relative_loss']:
        linf1_den = _linf(x0) + denominator_nonzero
        linf2_den = _linf(x1) + denominator_nonzero
    else:
        linf1_den = one
        linf2_den = one

    linf1_penalty = _linf(y[0] - x0) / linf1_den
    linf2_penalty = _linf(y[1] - x1) / linf2_den
    loss_linf = params['Linf_lam'] * (linf1_penalty + linf2_penalty)

    loss = loss1 + loss2 + loss3 + loss_linf

    return loss1, loss2, loss3, loss_linf, loss


def define_regularization(params, model):
    """Compute L1 and L2 regularization terms."""
    loss_l1 = Tensor(0.0, DTYPE)
    loss_l2 = Tensor(0.0, DTYPE)

    if params['L1_lam']:
        for parameter in model.trainable_params():
            loss_l1 = loss_l1 + params['L1_lam'] * REDUCE_SUM(ABS(parameter))

    if params['L2_lam']:
        for value in model.weights.values():
            loss_l2 = loss_l2 + params['L2_lam'] * 0.5 * REDUCE_SUM(SQUARE(value))

    return loss_l1, loss_l2


def compute_losses(model, x, params):
    loss1, loss2, loss3, loss_linf, loss = define_loss(model, x, params)
    loss_l1, loss_l2 = define_regularization(params, model)
    regularized_loss = loss + loss_l1 + loss_l2
    regularized_loss1 = loss1 + loss_l1 + loss_l2
    return {
        'loss1': loss1,
        'loss2': loss2,
        'loss3': loss3,
        'loss_linf': loss_linf,
        'loss': loss,
        'loss_l1': loss_l1,
        'loss_l2': loss_l2,
        'regularized_loss': regularized_loss,
        'regularized_loss1': regularized_loss1,
    }


class KoopmanLossCell(nn.Cell):
    def __init__(self, model, params, autoencoder_only=False):
        super().__init__(auto_prefix=False)
        self.model = model
        self.params = params
        self.autoencoder_only = autoencoder_only

    def construct(self, x):
        loss1, _, _, _, loss = define_loss(self.model, x, self.params)
        loss_l1, loss_l2 = define_regularization(self.params, self.model)
        if self.autoencoder_only:
            return loss1 + loss_l1 + loss_l2
        return loss + loss_l1 + loss_l2


def try_net(data_val, params):
    """Run one experiment for particular params and data."""
    model = net.create_koopman_net(params)
    model.set_train()

    max_shifts_to_stack = helperfns.num_shifts_in_stack(params)

    optimizer = helperfns.choose_optimizer(params, model.trainable_params())
    optimizer_autoencoder = helperfns.choose_optimizer(params, model.trainable_params())
    train_cell = nn.TrainOneStepCell(KoopmanLossCell(model, params, autoencoder_only=False), optimizer)
    train_cell_autoencoder = nn.TrainOneStepCell(KoopmanLossCell(model, params, autoencoder_only=True),
                                                 optimizer_autoencoder)
    train_cell.set_train()
    train_cell_autoencoder.set_train()

    csv_path = params['model_path'].replace('model', 'error')
    csv_path = csv_path.replace('ckpt', 'csv')
    print(csv_path)

    num_saved_per_file_pass = params['num_steps_per_file_pass'] / 20 + 1
    num_saved = np.floor(num_saved_per_file_pass * params['data_train_len'] * params['num_passes_per_file']).astype(int)
    train_val_error = np.zeros([num_saved, 16], dtype=np.float64)
    count = 0
    best_error = 10000.0

    data_val_tensor = helperfns.stack_data(data_val, max_shifts_to_stack, params['len_time'])
    data_val_ms = _to_tensor(data_val_tensor)

    start = time.time()
    finished = 0
    ms.save_checkpoint(model, params['model_path'])

    for f in range(params['data_train_len'] * params['num_passes_per_file']):
        if finished:
            break
        file_num = (f % params['data_train_len']) + 1

        if (params['data_train_len'] > 1) or (f == 0):
            data_train = np.loadtxt(('./data/%s_train%d_x.csv' % (params['data_name'], file_num)), delimiter=',',
                                    dtype=np.float64)
            data_train_tensor = helperfns.stack_data(data_train, max_shifts_to_stack, params['len_time'])
            num_examples = data_train_tensor.shape[1]
            batch_size = params['batch_size'] if params['batch_size'] else num_examples
            num_batches = max(1, int(np.floor(num_examples / batch_size)))

        ind = np.arange(num_examples)
        np.random.shuffle(ind)
        data_train_tensor = data_train_tensor[:, ind, :]

        for step in range(params['num_steps_per_batch'] * num_batches):
            if batch_size < data_train_tensor.shape[1]:
                offset = (step * batch_size) % (num_examples - batch_size)
            else:
                offset = 0

            batch_data_train = data_train_tensor[:, offset:(offset + batch_size), :]
            batch_ms = _to_tensor(batch_data_train)

            if (not params['been5min']) and params['auto_first']:
                train_cell_autoencoder(batch_ms)
            else:
                train_cell(batch_ms)

            if step % 20 == 0:
                model.set_train(False)
                train_losses = compute_losses(model, batch_ms, params)
                val_losses = compute_losses(model, data_val_ms, params)
                train_error = _scalar(train_losses['loss'])
                val_error = _scalar(val_losses['loss'])

                if val_error < (best_error - best_error * (10 ** (-5))):
                    best_error = val_error
                    ms.save_checkpoint(model, params['model_path'])
                    reg_train_err = _scalar(train_losses['regularized_loss'])
                    reg_val_err = _scalar(val_losses['regularized_loss'])
                    print("New best val error %f (with reg. train err %f and reg. val err %f)" % (
                        best_error, reg_train_err, reg_val_err))

                train_val_error[count, 0] = train_error
                train_val_error[count, 1] = val_error
                train_val_error[count, 2] = _scalar(train_losses['regularized_loss'])
                train_val_error[count, 3] = _scalar(val_losses['regularized_loss'])
                train_val_error[count, 4] = _scalar(train_losses['loss1'])
                train_val_error[count, 5] = _scalar(val_losses['loss1'])
                train_val_error[count, 6] = _scalar(train_losses['loss2'])
                train_val_error[count, 7] = _scalar(val_losses['loss2'])
                train_val_error[count, 8] = _scalar(train_losses['loss3'])
                train_val_error[count, 9] = _scalar(val_losses['loss3'])
                train_val_error[count, 10] = _scalar(train_losses['loss_linf'])
                train_val_error[count, 11] = _scalar(val_losses['loss_linf'])
                if np.isnan(train_val_error[count, 10]):
                    params['stop_condition'] = 'loss_Linf is nan'
                    finished = 1
                    break
                train_val_error[count, 12] = _scalar(train_losses['loss_l1'])
                train_val_error[count, 13] = _scalar(val_losses['loss_l1'])
                train_val_error[count, 14] = _scalar(train_losses['loss_l2'])
                train_val_error[count, 15] = _scalar(val_losses['loss_l2'])

                np.savetxt(csv_path, train_val_error, delimiter=',')
                finished, save_now = helperfns.check_progress(start, best_error, params)
                count = count + 1
                if save_now:
                    train_val_error_trunc = train_val_error[range(count), :]
                    helperfns.save_files(model, csv_path, train_val_error_trunc, params)
                if finished:
                    break
                model.set_train()

            if step > params['num_steps_per_file_pass']:
                params['stop_condition'] = 'reached num_steps_per_file_pass'
                break

    train_val_error = train_val_error[range(count), :]
    print(train_val_error)
    params['time_exp'] = time.time() - start
    if os.path.exists(params['model_path']):
        param_dict = ms.load_checkpoint(params['model_path'])
        ms.load_param_into_net(model, param_dict)
    helperfns.save_files(model, csv_path, train_val_error, params)


def main_exp(params):
    """Set up and run one random experiment."""
    helperfns.set_defaults(params)

    if not os.path.exists(params['folder_name']):
        os.makedirs(params['folder_name'])

    context.set_context(mode=context.PYNATIVE_MODE)
    ms.set_seed(params['seed'])
    np.random.seed(params['seed'])

    data_val = np.loadtxt(('./data/%s_val_x.csv' % (params['data_name'])), delimiter=',', dtype=np.float64)
    try_net(data_val, params)
