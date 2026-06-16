import argparse
import glob
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from postprocessing import notebookfns as nf


def load_best_model(pattern):
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError("No model parameter files match: %s" % pattern)
    best_path = None
    best_val = np.inf
    for path in candidates:
        with open(path, "rb") as f:
            params = pickle.load(f)
        score = params.get("minTest", params.get("minRegTest", np.inf))
        if score < best_val:
            best_val = score
            best_path = path
    return best_path


def load_long_test(path, len_time):
    data = np.loadtxt(path, delimiter=",")
    num_traj = data.shape[0] // len_time
    return data.reshape((num_traj, len_time, data.shape[1]))


def relative_l2_error(pred, truth):
    numerator = np.linalg.norm(pred - truth, axis=2)
    denominator = np.linalg.norm(truth, axis=2) + 1e-8
    return numerator / denominator


def first_threshold_time(errors, delta_t, threshold):
    mean_error = errors.mean(axis=0)
    over = np.where(mean_error > threshold)[0]
    if len(over) == 0:
        return np.nan
    return float(over[0] * delta_t)


def plot_error(time, rel_error, output_path):
    plt.figure(figsize=(7, 4))
    plt.plot(time, rel_error.mean(axis=0), label="mean relative L2")
    plt.fill_between(time, np.percentile(rel_error, 25, axis=0), np.percentile(rel_error, 75, axis=0),
                     alpha=0.25, label="25-75 percentile")
    plt.xlabel("time")
    plt.ylabel("relative prediction error")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_coordinate_rollout(time, truth, pred, output_path):
    labels = ["x", "y", "z"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(time, truth[:, i], color="black", linewidth=1.2, label="truth")
        ax.plot(time, pred[:, i], color="tab:red", linewidth=1.0, linestyle="--", label="prediction")
        ax.set_ylabel(labels[i])
    axes[0].legend()
    axes[-1].set_xlabel("time")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_attractor(truth, pred, output_path):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(truth[:, 0], truth[:, 1], truth[:, 2], color="black", linewidth=0.8, label="truth")
    ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], color="tab:red", linewidth=0.8, label="prediction")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate long-horizon Lorenz prediction.")
    parser.add_argument("--model", default="", help="Path to a *_model.pkl file. Defaults to best exp_lorenz model.")
    parser.add_argument("--model-glob", default="exp_lorenz_best/Lorenz*_model.pkl")
    parser.add_argument("--data", default="data/Lorenz_long_test_x.csv")
    parser.add_argument("--len-time", type=int, default=1001)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", default="postprocessing/lorenz_eval")
    args = parser.parse_args()

    model_path = args.model if args.model else load_best_model(args.model_glob)
    with open(model_path, "rb") as f:
        params = pickle.load(f)

    weights, biases = nf.load_weights_koopman(model_path, params['d'], params['num_omega_weights'],
                                              params['num_real'], params['num_complex_pairs'])
    trajectories = load_long_test(args.data, args.len_time)
    initial = trajectories[:, 0, :]
    steps = min(args.steps, args.len_time - 1)
    truth = trajectories[:, 1:steps + 1, :]

    pred = nf.PredictKoopmanNetOmegas(initial, weights, biases, params['delta_t'], steps,
                                      params['num_real'], params['num_complex_pairs'],
                                      params['num_encoder_weights'], params['num_omega_weights'],
                                      params['num_decoder_weights'])
    rel_error = relative_l2_error(pred, truth)
    mse_by_time = np.mean(np.mean((pred - truth) ** 2, axis=2), axis=0)
    time = np.arange(1, steps + 1) * params['delta_t']

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_path = os.path.join(args.output_dir, "lorenz_long_prediction_metrics.csv")
    metrics = np.column_stack([time, mse_by_time, rel_error.mean(axis=0), np.median(rel_error, axis=0)])
    np.savetxt(metrics_path, metrics, delimiter=",",
               header="time,mse,mean_relative_l2,median_relative_l2", comments="")

    summary_path = os.path.join(args.output_dir, "lorenz_long_prediction_summary.txt")
    with open(summary_path, "w") as f:
        f.write("model=%s\n" % model_path)
        f.write("steps=%d\n" % steps)
        f.write("mean_mse=%0.12e\n" % float(mse_by_time.mean()))
        f.write("final_mse=%0.12e\n" % float(mse_by_time[-1]))
        f.write("mean_relative_l2=%0.12e\n" % float(rel_error.mean()))
        f.write("final_relative_l2=%0.12e\n" % float(rel_error[:, -1].mean()))
        f.write("threshold=%0.6f\n" % args.threshold)
        f.write("first_threshold_time=%s\n" % first_threshold_time(rel_error, params['delta_t'], args.threshold))

    plot_error(time, rel_error, os.path.join(args.output_dir, "lorenz_relative_error.png"))
    plot_coordinate_rollout(time, truth[0], pred[0], os.path.join(args.output_dir, "lorenz_coordinate_rollout.png"))
    plot_attractor(truth[0], pred[0], os.path.join(args.output_dir, "lorenz_attractor_rollout.png"))

    print("Evaluated model: %s" % model_path)
    print("Saved metrics: %s" % metrics_path)
    print("Saved summary: %s" % summary_path)


if __name__ == "__main__":
    main()
