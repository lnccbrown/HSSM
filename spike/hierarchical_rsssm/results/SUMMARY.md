# Spike results

## Run and gates

| fit | sample min | div | depth | group R-hat max | group ESS bulk/tail min | person ESS min | person R-hat max | person >1.02 | a flips | gates failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent-Pperson_seed1 | 15.8 | 0 | 5.0 | 1.014 | 423/363 | 769 | 1.004 | 0.0% | – | group_rhat<=1.01, group_ess>=1000 |
| nopool_seed1 | 18.3 | 0 | 5.1 | 1.001 | 5760/3468 | 1359 | 1.005 | 0.0% | – | none |
| nopool_seed2 | 17.0 | 0 | 5.1 | 1.001 | 4849/3563 | 1144 | 1.004 | 0.0% | – | none |
| nopool_seed3 | 14.7 | 0 | 4.9 | 1.000 | 5767/3299 | 205 | 1.015 | 0.0% | – | person_ess>=400 |
| shift_global-Pperson-lapse_seed4 | 16.0 | 0 | 5.1 | 1.006 | 425/646 | 831 | 1.004 | 0.0% | – | group_ess>=1000 |
| shift_global-Pperson_seed1 | 14.1 | 0 | 5.0 | 1.007 | 597/604 | 783 | 1.005 | 0.0% | – | group_ess>=1000 |
| shift_pooled-Pglobal_seed1 | 16.1 | 0 | 5.0 | 1.009 | 608/902 | 2214 | 1.003 | 0.0% | – | group_ess>=1000 |
| shift_pooled-Pperson-lapse_seed4 | 30.7 | 0 | 5.1 | 1.362 | 9/30 | 6 | 1.737 | 15.6% | [9, 19] | group_rhat<=1.01, group_ess>=1000, person_ess>=400, person_rhat<=1.05, person_frac_rhat>1.02<=5%, no_label_flips_a |
| shift_pooled-Pperson_seed1 | 18.3 | 0 | 5.0 | 1.014 | 635/847 | 1161 | 1.007 | 0.0% | – | group_rhat<=1.01, group_ess>=1000 |
| shift_pooled-Pperson_seed2 | 20.2 | 0 | 5.4 | 1.015 | 665/958 | 631 | 1.007 | 0.0% | – | group_rhat<=1.01, group_ess>=1000 |
| shift_pooled-Pperson_seed3 | 21.6 | 0 | 5.2 | 1.008 | 530/914 | 1096 | 1.004 | 0.0% | – | group_ess>=1000 |
| shift_pooled-Pperson_seed4 | 19.4 | 0 | 5.2 | 1.710 | 6/15 | 6 | 1.741 | 22.5% | [9, 19] | group_rhat<=1.01, group_ess>=1000, person_ess>=400, person_rhat<=1.05, person_frac_rhat>1.02<=5%, no_label_flips_a |
| shift_pooled-Pperson_seed5_slowtest | 1.5 | 2 | 5.1 | 1.027 | 74/46 | 46 | 1.031 | 10.4% | – | no_divergences, group_rhat<=1.01, group_ess>=1000, person_ess>=400, person_frac_rhat>1.02<=5% |
| shift_positive-Pperson_seed1 | 14.0 | 0 | 5.0 | 1.009 | 611/826 | 1141 | 1.004 | 0.0% | – | group_ess>=1000 |
| shift_positive-Pperson_seed4 | 16.2 | 0 | 5.1 | 1.007 | 608/946 | 1272 | 1.004 | 0.0% | – | group_ess>=1000 |

## Recovery: person-level RMSE of posterior means (90% coverage)

| fit | v | a | z | t | P stay | v gap RMSE, small-gap people |
| --- | --- | --- | --- | --- | --- | --- |
| independent-Pperson_seed1 | 0.188 (82%) | 0.114 (82%) | 0.027 (85%) | 0.027 (95%) | 0.029 (98%) | 0.443 |
| nopool_seed1 | 0.257 (82%) | 0.153 (82%) | 0.035 (85%) | 0.032 (100%) | 0.036 (38%) | 0.300 |
| nopool_seed2 | 0.272 (82%) | 0.179 (82%) | 0.032 (95%) | 0.041 (90%) | 0.041 (30%) | 0.135 |
| nopool_seed3 | 0.135 (92%) | 0.135 (88%) | 0.026 (100%) | 0.031 (100%) | 0.033 (32%) | 0.137 |
| shift_global-Pperson-lapse_seed4 | 0.238 (88%) | 0.176 (70%) | 0.032 (85%) | 0.037 (80%) | 0.033 (92%) | 0.206 |
| shift_global-Pperson_seed1 | 0.225 (78%) | 0.153 (72%) | 0.030 (90%) | 0.033 (90%) | 0.029 (100%) | 0.595 |
| shift_pooled-Pglobal_seed1 | 0.215 (75%) | 0.125 (85%) | 0.027 (90%) | 0.028 (95%) | 0.035 (38%) | 0.370 |
| shift_pooled-Pperson-lapse_seed4 | 0.265 (90%) | 0.213 (80%) | 0.036 (85%) | 0.037 (80%) | 0.033 (92%) | 0.138 |
| shift_pooled-Pperson_seed1 | 0.198 (78%) | 0.108 (88%) | 0.026 (85%) | 0.028 (100%) | 0.030 (95%) | 0.464 |
| shift_pooled-Pperson_seed2 | 0.181 (92%) | 0.116 (90%) | 0.020 (100%) | 0.036 (85%) | 0.047 (92%) | 0.343 |
| shift_pooled-Pperson_seed3 | 0.145 (92%) | 0.115 (88%) | 0.020 (100%) | 0.027 (100%) | 0.029 (88%) | 0.307 |
| shift_pooled-Pperson_seed4 | 0.176 (92%) | 0.151 (90%) | 0.033 (85%) | 0.029 (85%) | 0.032 (85%) | 0.230 |
| shift_pooled-Pperson_seed5_slowtest | 0.283 (75%) | 0.111 (92%) | 0.032 (83%) | 0.022 (100%) | 0.071 (100%) | 0.275 |
| shift_positive-Pperson_seed1 | 0.208 (78%) | 0.112 (80%) | 0.027 (85%) | 0.028 (95%) | 0.030 (95%) | 0.489 |
| shift_positive-Pperson_seed4 | 0.168 (88%) | 0.125 (90%) | 0.036 (80%) | 0.028 (85%) | 0.033 (85%) | 0.309 |

## Population values outside their 90% interval

| fit | missed (true; posterior mean [5%, 95%]) |
| --- | --- |
| independent-Pperson_seed1 | sd_v0 (0.3; 0.1969 [0.1147, 0.294]); mu_g (0.4054651081081644; 0.2174 [0.0247, 0.3973]); sd_g (0.3; 0.4555 [0.3298, 0.6224]) |
| nopool_seed1 | none |
| nopool_seed2 | none |
| nopool_seed3 | none |
| shift_global-Pperson-lapse_seed4 | mu_g (0.4054651081081644; 0.0393 [-0.2443, 0.3046]); sd_g (0.3; 0.685 [0.4857, 0.9202]); p_outlier (0.05; 0.0791 [0.072, 0.0869]) |
| shift_global-Pperson_seed1 | sd_g (0.3; 0.4464 [0.3259, 0.6059]) |
| shift_pooled-Pglobal_seed1 | mu_g (0.4054651081081644; 0.1628 [-0.0426, 0.3666]); sd_g (0.3; 0.4883 [0.3556, 0.653]) |
| shift_pooled-Pperson-lapse_seed4 | mu_g (0.4054651081081644; -0.1026 [-0.4747, 0.2044]); sd_g (0.3; 0.6943 [0.4617, 0.9834]); sd_d (0.15; 0.2697 [0.1772, 0.3812]); mu_t (-1.2039728043259361; -1.1181 [-1.198, -1.0436]); p_outlier (0.05; 0.0797 [0.0723, 0.0873]) |
| shift_pooled-Pperson_seed1 | mu_g (0.4054651081081644; 0.2194 [0.0393, 0.3988]); sd_g (0.3; 0.4467 [0.3247, 0.6]) |
| shift_pooled-Pperson_seed2 | sd_g (0.3; 0.5397 [0.3827, 0.7377]) |
| shift_pooled-Pperson_seed3 | sd_g (0.3; 0.5744 [0.4045, 0.7835]); sd_t (0.2; 0.2923 [0.2102, 0.3964]); m_stay ([2.2, 2.9]; [2.4542, 2.6587] [[2.2028, 2.3901], [2.7126, 2.913]]) |
| shift_pooled-Pperson_seed4 | mu_g (0.4054651081081644; 0.0945 [-0.2972, 0.3741]); sd_g (0.3; 0.6566 [0.3798, 1.0626]); sd_d (0.15; 0.2621 [0.1722, 0.3784]) |
| shift_pooled-Pperson_seed5_slowtest | mu_z (0.1; -0.1015 [-0.3089, 0.0861]) |
| shift_positive-Pperson_seed1 | mu_g (0.4054651081081644; 0.2192 [0.0314, 0.4]); sd_g (0.3; 0.438 [0.3138, 0.5989]) |
| shift_positive-Pperson_seed4 | mu_g (0.4054651081081644; 0.1997 [-0.0155, 0.394]); sd_g (0.3; 0.5107 [0.3705, 0.6869]); mu_b (0.3364722366212129; 0.3958 [0.3442, 0.4467]) |

## Soft floor on t

| fit | trials faster than true t | max(t draw) − fastest RT | share of draws with some RT below t |
| --- | --- | --- | --- |
| independent-Pperson_seed1 | 0 | -0.035 | 0.0% |
| nopool_seed1 | 0 | -0.027 | 0.0% |
| nopool_seed2 | 0 | -0.018 | 0.0% |
| nopool_seed3 | 0 | -0.019 | 0.0% |
| shift_global-Pperson-lapse_seed4 | 3 | 0.254 | 100.0% |
| shift_global-Pperson_seed1 | 0 | -0.037 | 0.0% |
| shift_pooled-Pglobal_seed1 | 0 | -0.037 | 0.0% |
| shift_pooled-Pperson-lapse_seed4 | 3 | 0.247 | 100.0% |
| shift_pooled-Pperson_seed1 | 0 | -0.037 | 0.0% |
| shift_pooled-Pperson_seed2 | 0 | -0.021 | 0.0% |
| shift_pooled-Pperson_seed3 | 0 | -0.022 | 0.0% |
| shift_pooled-Pperson_seed4 | 0 | -0.029 | 0.0% |
| shift_pooled-Pperson_seed5_slowtest | 0 | -0.038 | 0.0% |
| shift_positive-Pperson_seed1 | 0 | -0.041 | 0.0% |
| shift_positive-Pperson_seed4 | 0 | -0.032 | 0.0% |
