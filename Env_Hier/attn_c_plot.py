import numpy as np, matplotlib.pyplot as plt, sys
d = np.load(sys.argv[1])                      # e.g. attn_C_seed1.npz
L0, L1m, dist = d["L0"], d["L1"], d["dist_tl"]*40
fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for l, (m, name) in enumerate([(L0,"Layer 0"), (L1m,"Layer 1")]):
    axb = ax[l].twinx()
    axb.plot(range(16), dist, "k--", lw=2, label="dist_next_TL (m)")   # feat 3 [[1]]
    for h in range(4):
        ax[l].plot(range(16), m[h][-1, :], marker="o", label=f"head {h}")  # last-query row [[6]]
    ax[l].set_ylabel(f"{name} attn (last query)"); ax[l].set_ylim(0, None)
    ax[l].legend(loc="upper left", fontsize=8)
ax[1].set_xlabel("history frame (0=oldest, 15=decision)")
fig.suptitle("Where the acting step attends vs. TL distance")
fig.savefig(sys.argv[1].replace(".npz", ".png"), dpi=150, bbox_inches="tight")
print("saved", sys.argv[1].replace(".npz", ".png"))
