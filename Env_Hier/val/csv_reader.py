import pandas as pd
df = pd.read_csv("D:/Official/TU Dresden/Master Thesis/02_Implementation/TE_AN/scripts/Env_Hier/eval_results.csv")
df.Agent = df.Agent.str.upper()                      # merge 'c' -> 'C' [[18]]
print(df.groupby(["Agent","seed"]).size())           # every cell MUST be 1
# dedup, keeping the last successful run of each cell:
df = df.drop_duplicates(subset=["Agent","seed"], keep="last").sort_values(["Agent","seed"])
print(df.shape)                                       # MUST be (15, ...)
df.to_csv("D:/Official/TU Dresden/Master Thesis/02_Implementation/TE_AN/scripts/Env_Hier/eval_results_clean.csv", index=False)
summary = df.groupby("Agent")[["success","red_light","fatal_lane","collision",
        "MCTE","CE_steer","jerk","collisions_per_km"]].agg(["mean","std"])
print(summary.round(4))
