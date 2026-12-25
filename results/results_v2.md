Final = mean of last 5 evals (960k-1M steps); Best = max eval; AUC = mean of all evals.
Each eval = 10 deterministic episodes. ± = population std across seeds.

| Algorithm   | Variant   |   Seeds |   Steps | Final       | Best        | AUC         |
|:------------|:----------|--------:|--------:|:------------|:------------|:------------|
| PPO         | base      |       5 | 1000000 | 5868 ± 412  | 6054 ± 505  | 4735 ± 209  |
| PPO         | lr_high   |       3 | 1000000 | 4556 ± 94   | 5437 ± 97   | 4218 ± 178  |
| PPO         | lr_low    |       3 | 1000000 | 5062 ± 704  | 5151 ± 758  | 3759 ± 788  |
| SAC         | base      |       5 | 1000000 | 10511 ± 752 | 10683 ± 810 | 8372 ± 465  |
| SAC         | lr_high   |       3 | 1000000 | 11693 ± 311 | 11975 ± 267 | 9781 ± 424  |
| SAC         | lr_low    |       3 | 1000000 | 7590 ± 988  | 7667 ± 1012 | 5612 ± 412  |
| TD3         | base      |       5 | 1000000 | 9786 ± 1335 | 9941 ± 1342 | 7967 ± 1094 |
| TD3         | lr_high   |       3 | 1000000 | 8860 ± 1025 | 9314 ± 1226 | 7668 ± 729  |
| TD3         | lr_low    |       3 | 1000000 | 10514 ± 208 | 10698 ± 184 | 8068 ± 203  |
