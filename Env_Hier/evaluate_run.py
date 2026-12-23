import os
import sys, csv 
import numpy as np
import torch as th
from tud_rl.common.configparser import ConfigFile
from custom_modules.config_proxy import AgentConfigFacade
from custom_modules.env_lstm_td3 import CarEnv
from custom_modules.agent_lstm_td3_dict import LSTMTD3DictAgent
from custom_modules.L1_agent import L1TD3Agent
from custom_modules.evaluate_hier import evaluate_policy

OBS_DIM = 11
ACT_DIM = 2
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
ARM = os.environ.get("EVAL_ARM", "C")
Base = os.environ.get("PROJECT_ROOT", os.getcwd())

c = ConfigFile("configs/carla_dict_td3.yaml")
env = CarEnv(seed=SEED, port=PORT)
c_proxy = AgentConfigFacade(c, env)
c_proxy._flat_config["buffer_transitions"] = 1000

L2 = LSTMTD3DictAgent(c_proxy, "LSTMTD3DictAgent")

ck2 = th.load(os.path.join(Base,"models","models_LSTM_TD3", f"seed_{SEED}", f"final_seed{SEED}.pth"), map_location=L2.device, weights_only=True)
L2.actor.load_state_dict(ck2["actor"])
L2.critic.load_state_dict(ck2["critic"])
L2.actor.eval()
L2.critic.eval()

if ARM == "A":
    class _FlatPlanner:
        def act(self, obs_window, noise=0.0):
            return np.array([0.0, -1.0], np.float32)
    L1 = _FlatPlanner()
else:
    backbone = "transformer" if ARM == "C" else "mlp"
    L1 = L1TD3Agent(OBS_DIM, ACT_DIM, c_proxy.Agent, backbone=backbone)
    tag = "L1_Transformer" if backbone == "transformer" else "L1_MLP"
    ckL1 = th.load(os.path.join(Base, "models", f"models_{tag}", f"seed_{SEED}",
                                f"final_seed{SEED}.pth"),
                                map_location=L1.device, weights_only=True)
    L1.actor.load_state_dict(ckL1["actor"])
    L1.actor.eval()
attn_path = os.path.join(Base, f"attn_C_seed{SEED}.npz") if ARM == "C" else None
agg, per_ep = evaluate_policy(L2, L1, env, n_episodes=20, eval_seed=12345, attn_out_path=attn_path)
env.close()
print(f"[EVAL {ARM} seed{SEED}]", {k: round(v,4) for k,v in agg.items()})

def log_agg(filename, arm, seed, agg):
    exists = os.path.isfile(filename)   
    with open(filename, "a", newline="") as f:
        row = {"Agent": arm, "seed": seed, **{k: round(v, 6) for k, v in agg.items()}}
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)
log_agg(os.path.join(Base, "eval_results.csv"), ARM, SEED, agg)