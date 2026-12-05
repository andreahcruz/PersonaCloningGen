# Evaluation protocol

Four development titles that were not the RAFT four: blog:1030, blog:1037, blog:1039, and blog:1047, condition p0. Confirmation topics stay closed. The 32-topic test stays closed.

Arms are the existing adapters only:

- checkpoint 250
- hybrid `670641bdf9cc4c89da08f04cf3e6f59b03ca8e6fbda7485286c38357e970dced`
- ordinary PPO `36d469830728b350fa4fbbabb1d1da0bfb042f4304880c52d90b7f971a868b12`
- refreshed hybrid `3311072ccef36e8a9477f93f94a048cdc39301838a4d09b01711497ea10c4427`

Each arm uses the title instruction, temperature 0.7, top_p 0.9, repetition penalty 1.15, and 2008 new tokens. No new Critique-Post-Edit training.

The local critic is a prompted copy of checkpoint 250. The released GRM and its P0815 rubric were not used. The hybrid loss used the code's default off-policy ratio `exp(log π)` and did not divide by a measured editing-behavior probability.
