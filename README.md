# Transformer-Enhanced Hierarchical Deep Reinforcement Learning for Autonomous Navigation

**Master's Thesis** — Technische Universität Dresden  
**Author:** Girish Bangalore Lakshminarayana  
**Reviewers:** Prof. Dr. rer. pol. Ostap Okhrin, Dr. rer. nat. Martin Treiber | **Supervisor:** M.Sc. Ankit Anil Chaudhari

---

## Abstract

Autonomous navigation requires learned driving policies to generate smooth, high-frequency control whilst simultaneously handling events that unfold over longer horizons, such as stopping at traffic lights. This thesis works with a Hierarchical Reinforcement Learning (HRL) approach to decoupling these roles in route-free, simulated lane following with traffic-light awareness within the CARLA simulator (`Town10HD_Opt`), an open-source simulation platform for autonomous driving research.

Primarily, it pairs a pretrained frozen recurrent Twin Delayed Deep Deterministic Policy Gradient (TD3) controller (L2), operating at 20 Hz on camera and numerical inputs, with a learned TD3 planner (L1) operating at 4 Hz. Without destination or route guidance, L1 modulates L2 exclusively through two scalar signals that modify L2's numerical inputs: a lateral reference offset and a stop request. We evaluate three agents across five random seeds, with 20 evaluation episodes each: the controller alone (A), the controller paired with a multilayer perceptron (MLP) planner using the latest observation (B), and the controller paired with a Transformer planner operating over a window of 16 observations (C).

Experimental results demonstrate a distinct behavioral trade-off rather than a net performance improvement. Both planners substantially reduced red-light termination rates from 0.61 (A) to 0.20 (B and C). However, as expected, they increased fatal lane marking termination rates from 0.03 (A) to 0.59 (B) and 0.73 (C), lowering overall episode success rates from 0.33 (A) to 0.11 (B) and 0.02 (C). Furthermore, the Transformer planner did not outperform the MLP planner in the current setup, but initial findings exhibit improvements on a self-attention basis. Transformer attention weights are examined descriptively across two selected windows without claiming causal explanations of planner actions.

This thesis contributes a transparent empirical characterization of hierarchical control separation and low-dimensional scalar interface constraints in CARLA. Although bounded by evaluation on a single map, five seeds, and a comparison between configurations B and C that jointly vary both network architecture and temporal access, the findings isolate critical failure modes in frozen-controller modulation and lay the groundwork for controlled architectural ablations and more reliable hierarchical autonomous driving systems.

**Keywords:** Hierarchical Reinforcement Learning, recurrent TD3, Transformer, CARLA, traffic-light compliance.