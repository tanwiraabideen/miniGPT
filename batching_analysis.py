import matplotlib.pyplot as plt

batch_sizes = [1, 2, 4, 8, 16, 32, 64]
throughput  = [42.36, 85.35, 156.06, 337.28, 586.66, 1167.38, 2040.18]  # tokens/sec
latency     = [973.5, 488.08, 261.36, 111.37, 70.97, 38.47, 22.99]      # seconds
memory      = [3.12, 3.13, 3.16, 3.23, 3.36, 3.36, 3.36]                # gb


fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 10))

# throughput
ax1.plot(batch_sizes, throughput, marker='o', color='tab:blue')
ax1.axhline(throughput[0], linestyle='--', alpha=0.4, color='gray')
ax1.set_ylabel("Throughput (tokens/sec)")
ax1.set_title("Throughput vs batch size")

# latency
ax2.plot(batch_sizes, latency, marker='o', color='tab:orange')
ax2.set_ylabel("Median latency (s)")
ax2.set_title("Latency vs batch size")

plt.tight_layout()
plt.savefig("batching_sweep.png", dpi=150, bbox_inches='tight')