import numpy as np

import mindspore as ms
from mindspore import Tensor, Parameter, nn, ops

import helperfns


DTYPE = ms.float32
NP_DTYPE = np.float32
MATMUL = ops.MatMul()
RELU = ops.ReLU()
SIGMOID = ops.Sigmoid()
EXP = ops.Exp()
COS = ops.Cos()
SIN = ops.Sin()
SQUARE = ops.Square()
CONCAT_AXIS1 = ops.Concat(axis=1)
STACK_AXIS1 = ops.Stack(axis=1)
STACK_AXIS2 = ops.Stack(axis=2)
REDUCE_SUM_KEEP = ops.ReduceSum(keep_dims=True)


def _as_tensor(array):
    return Tensor(np.asarray(array, dtype=NP_DTYPE), DTYPE)


def _truncated_normal(shape, stddev):
    size = int(np.prod(shape))
    values = np.empty(size, dtype=NP_DTYPE)
    filled = 0
    limit = 2.0 * stddev
    while filled < size:
        samples = np.random.normal(loc=0.0, scale=stddev, size=size - filled)
        samples = samples[np.abs(samples) <= limit]
        take = min(samples.size, size - filled)
        values[filled:filled + take] = samples[:take]
        filled += take
    return values.reshape(shape)


def weight_array(shape, var_name, distribution='tn', scale=0.1):
    if distribution == 'tn':
        initial = _truncated_normal(shape, scale)
    elif distribution == 'xavier':
        scale = 4 * np.sqrt(6.0 / (shape[0] + shape[1]))
        initial = np.random.uniform(-scale, scale, size=shape)
    elif distribution == 'dl':
        scale = 1.0 / np.sqrt(shape[0])
        initial = np.random.uniform(-scale, scale, size=shape)
    elif distribution == 'he':
        scale = np.sqrt(2.0 / shape[0])
        initial = np.random.normal(0.0, scale, size=shape)
    elif distribution == 'glorot_bengio':
        scale = np.sqrt(6.0 / (shape[0] + shape[1]))
        initial = np.random.uniform(-scale, scale, size=shape)
    else:
        initial = np.loadtxt(distribution, delimiter=',', dtype=np.float64)
        if (initial.shape[0] != shape[0]) or (initial.shape[1] != shape[1]):
            raise ValueError(
                'Initialization for %s is not correct shape. Expecting (%d,%d), but find (%d,%d) in %s.' % (
                    var_name, shape[0], shape[1], initial.shape[0], initial.shape[1], distribution))
    return np.asarray(initial, dtype=NP_DTYPE)


def bias_array(shape, var_name, distribution=''):
    if distribution:
        initial = np.genfromtxt(distribution, delimiter=',', dtype=NP_DTYPE)
        if initial.shape != tuple(shape):
            initial = np.reshape(initial, shape)
    else:
        initial = np.zeros(shape, dtype=NP_DTYPE)
    return np.asarray(initial, dtype=NP_DTYPE)


def weight_variable(shape, var_name, distribution='tn', scale=0.1):
    return Parameter(_as_tensor(weight_array(shape, var_name, distribution, scale)), name=var_name)


def bias_variable(shape, var_name, distribution=''):
    return Parameter(_as_tensor(bias_array(shape, var_name, distribution)), name=var_name)


class LinearLayer(nn.Cell):
    def __init__(self, in_width, out_width, weight_name, bias_name, dist_weight, dist_bias, scale):
        super().__init__()
        self.param_weight = weight_variable([in_width, out_width], weight_name, dist_weight, scale)
        self.param_bias = bias_variable([out_width], bias_name, dist_bias)

    def construct(self, x):
        return MATMUL(x, self.param_weight) + self.param_bias


class FeedForward(nn.Cell):
    def __init__(self, widths, dist_weights, dist_biases, scale, name, act_type='relu'):
        super().__init__()
        self.layers = []
        self.weights = {}
        self.biases = {}
        self.act_type = act_type

        for i in range(len(widths) - 1):
            ind = i + 1
            weight_name = 'W%s%d' % (name, ind)
            bias_name = 'b%s%d' % (name, ind)
            parameter_prefix = name.replace('_', '') + str(ind)
            layer = LinearLayer(widths[i], widths[i + 1],
                                'param_%s_%s' % (parameter_prefix, weight_name),
                                'param_%s_%s' % (parameter_prefix, bias_name),
                                dist_weights[ind - 1], dist_biases[ind - 1], scale)
            self.insert_child_to_cell('layer_%s%d' % (name.replace('_', ''), ind), layer)
            self.layers.append(layer)
            self.weights[weight_name] = layer.param_weight
            self.biases[bias_name] = layer.param_bias

    def construct(self, x):
        prev_layer = x
        num_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            prev_layer = layer(prev_layer)
            if i < num_layers - 1:
                prev_layer = apply_activation(prev_layer, self.act_type)
        return prev_layer


def apply_activation(x, act_type):
    if act_type == 'sigmoid':
        return SIGMOID(x)
    if act_type == 'relu':
        return RELU(x)
    if act_type == 'elu':
        if hasattr(ops, 'Elu'):
            return ops.Elu()(x)
        if hasattr(ops, 'ELU'):
            return ops.ELU()(x)
        raise AttributeError("This MindSpore version does not provide an ELU primitive")
    return x


def form_complex_conjugate_block(omegas, delta_t):
    scale = EXP(omegas[:, 1] * delta_t)
    entry11 = scale * COS(omegas[:, 0] * delta_t)
    entry12 = scale * SIN(omegas[:, 0] * delta_t)
    row1 = STACK_AXIS1((entry11, -entry12))
    row2 = STACK_AXIS1((entry12, entry11))
    return STACK_AXIS2((row1, row2))


def varying_multiply(y, omegas, delta_t, num_real, num_complex_pairs):
    complex_list = []
    for j in range(num_complex_pairs):
        ind = 2 * j
        pair = y[:, ind:ind + 2]
        omega = omegas[j]
        scale = EXP(omega[:, 1:2] * delta_t)
        cos_term = COS(omega[:, 0:1] * delta_t)
        sin_term = SIN(omega[:, 0:1] * delta_t)
        first = scale * (cos_term * pair[:, 0:1] - sin_term * pair[:, 1:2])
        second = scale * (sin_term * pair[:, 0:1] + cos_term * pair[:, 1:2])
        complex_list.append(CONCAT_AXIS1((first, second)))

    real_list = []
    for j in range(num_real):
        ind = 2 * num_complex_pairs + j
        real_list.append(y[:, ind:ind + 1] * EXP(omegas[num_complex_pairs + j] * delta_t))

    if complex_list and real_list:
        return CONCAT_AXIS1(tuple(complex_list + real_list))
    if complex_list:
        return CONCAT_AXIS1(tuple(complex_list))
    return CONCAT_AXIS1(tuple(real_list))


class KoopmanNet(nn.Cell):
    def __init__(self, params):
        super().__init__()
        self.params = params
        depth = int((params['d'] - 4) / 2)
        self.num_shifts_max = helperfns.num_shifts_in_stack(params)

        encoder_widths = params['widths'][0:depth + 2]
        self.encoder = FeedForward(encoder_widths,
                                   dist_weights=params['dist_weights'][0:depth + 1],
                                   dist_biases=params['dist_biases'][0:depth + 1],
                                   scale=params['scale'],
                                   name='E',
                                   act_type=params['act_type'])
        params['num_encoder_weights'] = len(self.encoder.weights)

        self.omega_complex = []
        self.omega_real = []
        params['num_omega_weights'] = len(params['widths_omega_real']) - 1

        for j in range(params['num_complex_pairs']):
            omega_net = FeedForward(params['widths_omega_complex'],
                                    dist_weights=params['dist_weights_omega'],
                                    dist_biases=params['dist_biases_omega'],
                                    scale=params['scale_omega'],
                                    name='OC%d_' % (j + 1),
                                    act_type=params['act_type'])
            self.insert_child_to_cell('omega_complex_%d' % (j + 1), omega_net)
            self.omega_complex.append(omega_net)

        for j in range(params['num_real']):
            omega_net = FeedForward(params['widths_omega_real'],
                                    dist_weights=params['dist_weights_omega'],
                                    dist_biases=params['dist_biases_omega'],
                                    scale=params['scale_omega'],
                                    name='OR%d_' % (j + 1),
                                    act_type=params['act_type'])
            self.insert_child_to_cell('omega_real_%d' % (j + 1), omega_net)
            self.omega_real.append(omega_net)

        num_widths = len(params['widths'])
        decoder_widths = params['widths'][depth + 2:num_widths]
        self.decoder = FeedForward(decoder_widths,
                                   dist_weights=params['dist_weights'][depth + 2:],
                                   dist_biases=params['dist_biases'][depth + 2:],
                                   scale=params['scale'],
                                   name='D',
                                   act_type=params['act_type'])
        params['num_decoder_weights'] = depth + 1
        self.weights, self.biases = self._collect_weight_bias_dicts()

    def _collect_weight_bias_dicts(self):
        weights = {}
        biases = {}
        for one_net in [self.encoder, self.decoder]:
            weights.update(one_net.weights)
            biases.update(one_net.biases)
        for one_net in self.omega_complex:
            weights.update(one_net.weights)
            biases.update(one_net.biases)
        for one_net in self.omega_real:
            weights.update(one_net.weights)
            biases.update(one_net.biases)
        return weights, biases

    def encoder_apply_one_shift(self, x_shift):
        return self.encoder(x_shift)

    def decoder_apply(self, ycoords):
        return self.decoder(ycoords)

    def omega_net_apply(self, ycoords):
        omegas = []
        for j in range(self.params['num_complex_pairs']):
            ind = 2 * j
            pair_of_columns = ycoords[:, ind:ind + 2]
            radius_of_pair = REDUCE_SUM_KEEP(SQUARE(pair_of_columns), 1)
            omegas.append(self.omega_complex[j](radius_of_pair))

        for j in range(self.params['num_real']):
            ind = 2 * self.params['num_complex_pairs'] + j
            one_column = ycoords[:, ind:ind + 1]
            omegas.append(self.omega_real[j](one_column))
        return omegas

    def encode_shifts(self, x):
        g_list = []
        for j in range(self.params['num_shifts_middle'] + 1):
            shift = 0 if j == 0 else self.params['shifts_middle'][j - 1]
            g_list.append(self.encoder_apply_one_shift(x[shift, :, :]))
        return g_list

    def construct(self, x):
        g_list = self.encode_shifts(x)
        y = []
        encoded_layer = g_list[0]
        y.append(self.decoder_apply(encoded_layer))

        omegas = self.omega_net_apply(encoded_layer)
        advanced_layer = varying_multiply(encoded_layer, omegas, self.params['delta_t'],
                                          self.params['num_real'], self.params['num_complex_pairs'])

        for j in range(max(self.params['shifts'])):
            if (j + 1) in self.params['shifts']:
                y.append(self.decoder_apply(advanced_layer))
            omegas = self.omega_net_apply(advanced_layer)
            advanced_layer = varying_multiply(advanced_layer, omegas, self.params['delta_t'],
                                              self.params['num_real'], self.params['num_complex_pairs'])

        if len(y) != (len(self.params['shifts']) + 1):
            raise ValueError('length(y) not proper length: check create_koopman_net code and params[shifts]')
        return y, g_list


def create_koopman_net(params):
    return KoopmanNet(params)


def encoder_apply_one_shift(prev_layer, weights, biases, act_type, name='E', num_encoder_weights=1):
    for i in range(num_encoder_weights - 1):
        prev_layer = MATMUL(prev_layer, weights['W%s%d' % (name, i + 1)]) + biases['b%s%d' % (name, i + 1)]
        prev_layer = apply_activation(prev_layer, act_type)
    return MATMUL(prev_layer, weights['W%s%d' % (name, num_encoder_weights)]) + biases[
        'b%s%d' % (name, num_encoder_weights)]


def omega_net_apply(params, ycoords, weights, biases):
    omegas = []
    for j in range(params['num_complex_pairs']):
        temp_name = 'OC%d_' % (j + 1)
        ind = 2 * j
        pair_of_columns = ycoords[:, ind:ind + 2]
        radius_of_pair = REDUCE_SUM_KEEP(SQUARE(pair_of_columns), 1)
        omegas.append(encoder_apply_one_shift(radius_of_pair, weights, biases, params['act_type'],
                                              name=temp_name, num_encoder_weights=params['num_omega_weights']))
    for j in range(params['num_real']):
        temp_name = 'OR%d_' % (j + 1)
        ind = 2 * params['num_complex_pairs'] + j
        one_column = ycoords[:, ind:ind + 1]
        omegas.append(encoder_apply_one_shift(one_column, weights, biases, params['act_type'],
                                              name=temp_name, num_encoder_weights=params['num_omega_weights']))
    return omegas
