# Spike results

## Run and gates

| fit | sample min | div | depth | group R-hat max | group ESS bulk/tail min | person ESS min | person R-hat max | person >1.02 | a flips | gates failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shift_pooled-Pperson_seed1 | 18.3 | 0 | 5.0 | 1.014 | 635/847 | 1161 | 1.007 | 0.0% | – | group_rhat<=1.01, group_ess>=1000 |
| shift_pooled-Pperson_seed2 | 20.2 | 0 | 5.4 | 1.015 | 665/958 | 631 | 1.007 | 0.0% | – | group_rhat<=1.01, group_ess>=1000 |
| shift_pooled-Pperson_seed3 | 21.6 | 0 | 5.2 | 1.008 | 530/914 | 1096 | 1.004 | 0.0% | – | group_ess>=1000 |

## Recovery: person-level RMSE of posterior means (90% coverage)

| fit | v | a | z | t | P stay | v gap RMSE, small-gap people |
| --- | --- | --- | --- | --- | --- | --- |
| shift_pooled-Pperson_seed1 | 0.198 (78%) | 0.108 (88%) | 0.026 (85%) | 0.028 (100%) | 0.030 (95%) | 0.464 |
| shift_pooled-Pperson_seed2 | 0.181 (92%) | 0.116 (90%) | 0.020 (100%) | 0.036 (85%) | 0.047 (92%) | 0.343 |
| shift_pooled-Pperson_seed3 | 0.145 (92%) | 0.115 (88%) | 0.020 (100%) | 0.027 (100%) | 0.029 (88%) | 0.307 |

## Population values outside their 90% interval

| fit | missed (true; posterior mean [5%, 95%]) |
| --- | --- |
| shift_pooled-Pperson_seed1 | mu_g (0.4054651081081644; 0.2194 [0.0393, 0.3988]); sd_g (0.3; 0.4467 [0.3247, 0.6]) |
| shift_pooled-Pperson_seed2 | sd_g (0.3; 0.5397 [0.3827, 0.7377]) |
| shift_pooled-Pperson_seed3 | sd_g (0.3; 0.5744 [0.4045, 0.7835]); sd_t (0.2; 0.2923 [0.2102, 0.3964]); m_stay ([2.2, 2.9]; [2.4542, 2.6587] [[2.2028, 2.3901], [2.7126, 2.913]]) |

## Soft floor on t

| fit | trials faster than true t | max(t draw) − fastest RT | share of draws with some RT below t |
| --- | --- | --- | --- |
| shift_pooled-Pperson_seed1 | 0 | -0.037 | 0.0% |
| shift_pooled-Pperson_seed2 | 0 | -0.021 | 0.0% |
| shift_pooled-Pperson_seed3 | 0 | -0.022 | 0.0% |
