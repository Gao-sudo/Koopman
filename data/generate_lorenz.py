import os

import numpy as np


SIGMA = 10.0
RHO = 28.0
BETA = 8.0 / 3.0


def lorenz_rhs(x):
    dx = np.empty_like(x)
    dx[:, 0] = SIGMA * (x[:, 1] - x[:, 0])
    dx[:, 1] = x[:, 0] * (RHO - x[:, 2]) - x[:, 1]
    dx[:, 2] = x[:, 0] * x[:, 1] - BETA * x[:, 2]
    return dx


def rk4_step(x, dt):
    k1 = lorenz_rhs(x)
    k2 = lorenz_rhs(x + 0.5 * dt * k1)
    k3 = lorenz_rhs(x + 0.5 * dt * k2)
    k4 = lorenz_rhs(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate(initial_conditions, len_time, dt, burn_in_steps=100):
    x = initial_conditions.astype(np.float64).copy()
    for _ in range(burn_in_steps):
        x = rk4_step(x, dt)

    trajectories = np.zeros((x.shape[0], len_time, 3), dtype=np.float64)
    for step in range(len_time):
        trajectories[:, step, :] = x
        x = rk4_step(x, dt)
    return trajectories


def flatten_trajectories(trajectories):
    return trajectories.reshape((-1, trajectories.shape[-1]))


def save_csv(path, trajectories):
    np.savetxt(path, flatten_trajectories(trajectories), delimiter=",", fmt="%.10e")


def main():
    rng = np.random.default_rng(1234)
    out_dir = os.path.dirname(os.path.abspath(__file__))

    dt = 0.01
    len_time = 101
    num_train = 1500
    num_val = 300
    num_test = 300
    num_long_test = 64
    len_long = 1001

    total = num_train + num_val + num_test + num_long_test
    initial_conditions = rng.uniform(low=[-16.0, -18.0, 8.0], high=[16.0, 18.0, 45.0], size=(total, 3))

    train_raw = simulate(initial_conditions[:num_train], len_time, dt)
    val_raw = simulate(initial_conditions[num_train:num_train + num_val], len_time, dt)
    test_raw = simulate(initial_conditions[num_train + num_val:num_train + num_val + num_test], len_time, dt)
    long_raw = simulate(initial_conditions[-num_long_test:], len_long, dt)

    mean = flatten_trajectories(train_raw).mean(axis=0)
    std = flatten_trajectories(train_raw).std(axis=0)

    def normalize(trajectories):
        return (trajectories - mean) / std

    save_csv(os.path.join(out_dir, "Lorenz_train1_x.csv"), normalize(train_raw))
    save_csv(os.path.join(out_dir, "Lorenz_val_x.csv"), normalize(val_raw))
    save_csv(os.path.join(out_dir, "Lorenz_test_x.csv"), normalize(test_raw))
    save_csv(os.path.join(out_dir, "Lorenz_long_test_x.csv"), normalize(long_raw))

    np.savez(os.path.join(out_dir, "Lorenz_normalization.npz"), mean=mean, std=std, dt=dt,
             sigma=SIGMA, rho=RHO, beta=BETA)
    print("Saved Lorenz datasets to %s" % out_dir)
    print("mean =", mean)
    print("std =", std)


if __name__ == "__main__":
    main()
