def plot_allreduce(csv_file):
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = pd.read_csv(csv_file)
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="data_size_mb", y="throughput_mb_s", hue="num_gpus", marker="o")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Data Size (MB)")
    plt.ylabel("Throughput (MB/s)")
    plt.title("Allreduce Throughput vs Data Size")
    plt.legend(title="Number of GPUs")
    plt.grid(True, which="both", ls="--", lw=0.5)
    plt.savefig("allreduce_benchmark.png")

if __name__ == "__main__":
    plot_allreduce("allreduce.csv")