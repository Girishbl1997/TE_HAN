
import numpy as np
import torch as th
import random
from collections import deque
   
@th.no_grad()
def evaluate_policy(L2, L1, env, k=5, SL=16, n_episodes=20,
                    lane_width=3.5,eval_seed=12345,
                    max_steps=700, attn_out_path=None):
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    th.manual_seed(eval_seed)

    def _reset_L2():
        z = lambda: th.zeros(1, 1, L2.hidden_size, device=L2.device)
        return (z(),z()), th.zeros(1, 1, L2.num_actions, device=L2.device)
    
    ep_metrics = []
    attn_best = {"dist": 2.0, "win":None}
    for _ in range(n_episodes):
        obs, _ = env.reset()
        h_a, prev_a  = _reset_L2()

        win = deque([env.get_L1_features() for _ in range(SL)], maxlen=SL)
        dwin = deque([win[-1] for _ in range(SL)], maxlen=SL)
        env.set_plan(0.0, 0.0)

        rewards, ref_devs = [], []
        wp_devs, steers, jerks = [], [], []
        term_reason = {}
        steps = 0
        terminated = truncated = False
        q0 = None
        gamma = 0.99

        while not (terminated or truncated) and steps < max_steps + 5:
            if steps % k == 0:      
                dwin.append(win[-1].copy())
                w = np.stack(dwin)
                a1 = L1.act(w, noise=0.0)  # deterministic planner
                off_cmd = float(np.clip(a1[0], -1.0, 1.0))
                gate_cmd = 0.5*(float(a1[1]) + 1.0)     
                env.set_plan(off_cmd, gate_cmd)
                f = win[-1]
                if f[4] >= 0.5 and f[3] < attn_best["dist"]:
                    attn_best = {"dist": float(f[3]), "win": w.copy()}

            if steps % L2.history_length == 0:
                h_a, _ = _reset_L2()
                
            s = {"image": th.tensor(obs["image"], dtype=th.float32,
                                    device=L2.device).unsqueeze(0).unsqueeze(0) / 255.0,
                 "kinematics": th.tensor(obs["kinematics"], dtype=th.float32,
                                         device=L2.device).unsqueeze(0).unsqueeze(0)}

            f = L2.critic.encode(s)
            a_t, _, h_a = L2.actor(f, h_a, prev_a)    
            if steps == 0:
                hz = th.zeros(1, 1, L2.hidden_size, device=L2.device)
                a_past0 = th.zeros(1, 1, L2.num_actions, device=L2.device)
                q1_0, _ = L2.critic.single_forward(f, a_t, (hz,hz), a_past0) 
                q0 = float(q1_0.flatten()[0])         
            action = a_t.cpu().numpy().flatten()
            
            obs, r, terminated, truncated, info = env.step(action)
            prev_a = th.tensor(action, dtype=th.float32, device=L2.device).reshape(1, 1, -1)
            win.append(env.get_L1_features())
            rewards.append(r)               
            
            if info.get("Kmph", 0.0) > 1.0:
                wp_devs.append(info.get("wp_dev", 0.0))
                ref_devs.append(abs(info.get("signed_c_dev", 0.0)))
            steers.append(abs(float(action[0])))
            jerks.append(info.get("steer_diff", 0.0))
            term_reason = info.get("termination_reason", {})
            
            steps += 1

        success = (float(info.get("distance", 0.0 )) >= 50.0 
                   and not (term_reason.get("collision") or term_reason.get("fatal_lane")
                        or term_reason.get("lock") or term_reason.get("red_light")
                        or term_reason.get("wp_dev_exceeded")))

        ep_metrics.append({
            "ret_scaled": float(np.sum(rewards)),
            "length":     steps,
            "distance":   float(info.get("distance", 0.0)),
            "success":    float(success),
            "collision":  float(bool(term_reason.get("collision"))),
            "fatal_lane": float(bool(term_reason.get("fatal_lane"))),
            "red_light":  float(bool(term_reason.get("red_light"))),
            "TrackErr":   (float(np.mean(ref_devs)) / lane_width) if ref_devs else 0.0, # L1 reference
            "MCTE":       (float(np.mean(wp_devs)) / lane_width) if wp_devs else 0.0,
            "CE_steer":   float(np.mean(steers)),
            "jerk":       float(np.mean(jerks)),
            "QMC":      (q0 - float(sum((gamma**t) *rw for t, rw in enumerate(rewards)))) # Diagnostic only, not a metric
            if q0 is not None else 0.0,
        })

    agg = {kk: float(np.mean([m[kk] for m in ep_metrics])) for kk in ep_metrics[0]}
    dist_km = max(sum(m["distance"] for m in ep_metrics) / 1000.0, 1e-6)
    agg["collisions_per_km"] = sum(m["collision"] for m in ep_metrics) / dist_km

    if attn_out_path and attn_best["win"] is not None and hasattr(L1, "actor") and hasattr(L1.actor, "attn_over_window"):
        wt = th.tensor(attn_best["win"], dtype=th.float32, device=L1.device).unsqueeze(0)
        maps = [m[0].cpu().numpy() for m in L1.actor.attn_over_window(wt)]
        np.savez(attn_out_path, window=attn_best["win"], L0=maps[0], L1=maps[1],
                 dist_tl=attn_best["win"][:,3], red=attn_best["win"][:,4])
        print(f"attention saved {attn_out_path} (dist_TL={attn_best['dist']*40:.1f} m)")

    return agg, ep_metrics
