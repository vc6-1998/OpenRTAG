# Additional downstream results

These tables report the supplementary node-clustering and link-prediction experiments under individual text, structure, and label degradations. Each numeric cell gives the mean ± sample standard deviation over training seeds 2025, 2026, and 2027. Values are recomputed from archived per-seed scores and shown to four decimal places. If multiple archived records match a reported cell at its original precision, the table uses the earliest matching record. Both display precisions round the unrounded aggregate directly. A dash marks a configuration without a reported score.

- **Node clustering.** A supervised GCN learns embeddings from labeled training nodes. K-means clusters the embeddings and validation NMI selects the epoch for the reported test NMI. The label-imbalance setting scores minority-class validation and test nodes in the retained graph.
- **Link prediction.** The evaluator splits the edges of the graph it receives and selects the epoch by validation ROC AUC. For a method that edits the graph before evaluation, the split uses that edited graph, so the test edges can differ from those used for BaseModel. Read the resulting AUC as performance on the method's evaluation graph. A direct repair comparison on a common prediction target requires shared test positives and negatives.

The [technical supplement](technical-supplement.md#experiment-protocol) describes the benchmark settings. The [task guide](reproduction.md#node-clustering-and-link-prediction) provides commands and split details.

## Q2 text degradation — Node clustering (NMI)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text noise | BaseModel | 0.5547 ± 0.0025 | 0.5509 ± 0.0071 | 0.0195 ± 0.0012 | 0.4789 ± 0.0025 | 0.3901 ± 0.0016 | 0.1374 ± 0.0020 | 0.3620 ± 0.0028 | 0.3062 ± 0.0011 | 0.4375 ± 0.0020 |
| Text noise | CTD_MLM | 0.5543 ± 0.0074 | 0.5439 ± 0.0044 | 0.0177 ± 0.0037 | 0.4799 ± 0.0019 | 0.3962 ± 0.0019 | 0.1358 ± 0.0019 | 0.3614 ± 0.0018 | 0.3039 ± 0.0023 | 0.4364 ± 0.0012 |
| Text noise | BertDenoise | 0.5535 ± 0.0044 | 0.5474 ± 0.0019 | 0.0200 ± 0.0038 | 0.4797 ± 0.0012 | 0.3962 ± 0.0019 | 0.1359 ± 0.0005 | 0.3602 ± 0.0034 | — | — |
| Text noise | RegexDenoise | 0.5425 ± 0.0079 | 0.5515 ± 0.0025 | 0.0102 ± 0.0012 | 0.4699 ± 0.0027 | 0.3872 ± 0.0046 | 0.1375 ± 0.0022 | 0.3612 ± 0.0034 | — | — |
| Text sparsity | BaseModel | 0.5695 ± 0.0082 | 0.4367 ± 0.0076 | 0.0255 ± 0.0006 | 0.4385 ± 0.0031 | 0.4477 ± 0.0054 | 0.1404 ± 0.0029 | 0.4123 ± 0.0012 | 0.3335 ± 0.0031 | 0.4304 ± 0.0037 |
| Text sparsity | BertComplete | 0.5633 ± 0.0028 | 0.4464 ± 0.0175 | 0.0184 ± 0.0017 | — | 0.4480 ± 0.0058 | — | — | — | 0.4303 ± 0.0020 |
| Text sparsity | NgramComplete | 0.5712 ± 0.0084 | 0.4362 ± 0.0110 | 0.0244 ± 0.0009 | 0.4350 ± 0.0035 | 0.4499 ± 0.0036 | 0.1445 ± 0.0030 | 0.4094 ± 0.0032 | 0.3328 ± 0.0032 | 0.4321 ± 0.0020 |
| Text sparsity | PoDA | 0.5777 ± 0.0124 | 0.4523 ± 0.0045 | 0.0226 ± 0.0043 | — | 0.4392 ± 0.0007 | — | — | — | — |
| Text sparsity | UltraTAG_S | 0.5704 ± 0.0056 | 0.4489 ± 0.0041 | 0.0168 ± 0.0009 | 0.4286 ± 0.0056 | 0.4175 ± 0.0115 | 0.1412 ± 0.0014 | — | — | 0.4297 ± 0.0019 |
| Text imbalance | BaseModel | 0.5095 ± 0.0075 | 0.5420 ± 0.0095 | 0.1161 ± 0.0033 | 0.4763 ± 0.0039 | 0.5214 ± 0.0038 | 0.1780 ± 0.0016 | 0.4160 ± 0.0010 | 0.2699 ± 0.0022 | 0.4388 ± 0.0006 |
| Text imbalance | BertComplete | — | 0.5515 ± 0.0041 | 0.1235 ± 0.0042 | 0.4808 ± 0.0004 | 0.5202 ± 0.0031 | 0.1820 ± 0.0023 | 0.4143 ± 0.0012 | — | — |
| Text imbalance | NgramComplete | 0.5048 ± 0.0115 | 0.5354 ± 0.0139 | 0.0998 ± 0.0055 | 0.4748 ± 0.0016 | 0.5214 ± 0.0060 | 0.1810 ± 0.0010 | 0.4148 ± 0.0008 | — | — |
| Text imbalance | PoDA | 0.5507 ± 0.0092 | 0.5178 ± 0.0222 | 0.1534 ± 0.0061 | — | 0.4960 ± 0.0020 | 0.1825 ± 0.0006 | — | — | — |
| Text imbalance | UltraTAG_S | 0.5534 ± 0.0024 | 0.4862 ± 0.0087 | 0.1655 ± 0.0016 | 0.4409 ± 0.0072 | 0.4767 ± 0.0023 | 0.1733 ± 0.0013 | — | — | — |

## Q2 text degradation — Link prediction (ROC AUC)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text noise | BaseModel | 0.8769 ± 0.0144 | 0.9232 ± 0.0039 | 0.8910 ± 0.0018 | 0.9436 ± 0.0014 | 0.9305 ± 0.0042 | 0.8589 ± 0.0119 | 0.9527 ± 0.0009 | 0.9507 ± 0.0002 | 0.9593 ± 0.0035 |
| Text noise | CTD_MLM | 0.8733 ± 0.0125 | 0.9210 ± 0.0041 | 0.8905 ± 0.0019 | 0.9439 ± 0.0043 | 0.9296 ± 0.0043 | 0.8596 ± 0.0141 | 0.9527 ± 0.0014 | 0.9505 ± 0.0002 | 0.9591 ± 0.0034 |
| Text noise | BertDenoise | 0.8742 ± 0.0097 | 0.9210 ± 0.0041 | 0.8905 ± 0.0018 | 0.9439 ± 0.0043 | 0.9295 ± 0.0043 | 0.8587 ± 0.0096 | 0.9527 ± 0.0014 | — | — |
| Text noise | RegexDenoise | 0.8753 ± 0.0165 | 0.9250 ± 0.0025 | 0.8942 ± 0.0021 | 0.9437 ± 0.0028 | 0.9301 ± 0.0038 | 0.8540 ± 0.0070 | 0.9535 ± 0.0015 | — | — |
| Text sparsity | BaseModel | 0.8763 ± 0.0124 | 0.8850 ± 0.0046 | 0.8996 ± 0.0068 | 0.9394 ± 0.0002 | 0.9453 ± 0.0047 | 0.8809 ± 0.0169 | 0.9425 ± 0.0087 | 0.9548 ± 0.0007 | 0.9574 ± 0.0003 |
| Text sparsity | BertComplete | 0.8688 ± 0.0184 | 0.8866 ± 0.0042 | 0.8990 ± 0.0090 | — | 0.9459 ± 0.0045 | — | 0.9409 ± 0.0070 | — | 0.9573 ± 0.0005 |
| Text sparsity | NgramComplete | 0.8713 ± 0.0194 | 0.8835 ± 0.0057 | 0.9001 ± 0.0068 | 0.9394 ± 0.0004 | 0.9457 ± 0.0043 | 0.8848 ± 0.0200 | 0.9423 ± 0.0087 | 0.9549 ± 0.0006 | 0.9574 ± 0.0005 |
| Text sparsity | PoDA | 0.8770 ± 0.0190 | 0.8805 ± 0.0050 | 0.8963 ± 0.0024 | — | 0.9443 ± 0.0045 | — | — | — | — |
| Text sparsity | UltraTAG_S | 0.8689 ± 0.0121 | 0.8750 ± 0.0049 | 0.9074 ± 0.0053 | 0.9380 ± 0.0017 | 0.9398 ± 0.0060 | 0.8908 ± 0.0140 | — | — | 0.9555 ± 0.0015 |
| Text imbalance | BaseModel | 0.8719 ± 0.0086 | 0.9211 ± 0.0055 | 0.8813 ± 0.0026 | 0.9424 ± 0.0007 | 0.9216 ± 0.0088 | 0.8606 ± 0.0222 | 0.9511 ± 0.0009 | 0.9451 ± 0.0006 | 0.9569 ± 0.0033 |
| Text imbalance | BertComplete | — | 0.9214 ± 0.0039 | 0.8796 ± 0.0014 | 0.9419 ± 0.0014 | 0.9254 ± 0.0073 | 0.8599 ± 0.0173 | 0.9508 ± 0.0010 | — | — |
| Text imbalance | NgramComplete | 0.8712 ± 0.0133 | 0.9218 ± 0.0069 | 0.8794 ± 0.0033 | 0.9415 ± 0.0000 | 0.9221 ± 0.0087 | 0.8615 ± 0.0186 | 0.9511 ± 0.0011 | — | — |
| Text imbalance | PoDA | 0.8789 ± 0.0088 | 0.9068 ± 0.0046 | 0.8853 ± 0.0024 | — | 0.9235 ± 0.0064 | 0.8890 ± 0.0058 | — | — | — |
| Text imbalance | UltraTAG_S | 0.8811 ± 0.0044 | 0.8991 ± 0.0044 | 0.8959 ± 0.0025 | 0.9391 ± 0.0007 | 0.9233 ± 0.0073 | 0.8873 ± 0.0015 | — | — | — |

## Q3 structure degradation — Node clustering (NMI)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Structure noise | BaseModel | 0.6080 ± 0.0065 | 0.4589 ± 0.0087 | 0.0115 ± 0.0009 | 0.3171 ± 0.0033 | 0.3839 ± 0.0043 | 0.1172 ± 0.0032 | 0.3149 ± 0.0018 | 0.2601 ± 0.0030 | 0.3751 ± 0.0015 |
| Structure noise | GAugLLM | 0.5142 ± 0.0010 | 0.4380 ± 0.0053 | 0.0159 ± 0.0020 | 0.4031 ± 0.0034 | 0.4661 ± 0.0053 | 0.1295 ± 0.0032 | — | — | — |
| Structure noise | GraphEdit | 0.6610 ± 0.0013 | 0.5326 ± 0.0072 | 0.0294 ± 0.0023 | 0.4664 ± 0.0030 | 0.5322 ± 0.0054 | 0.1745 ± 0.0012 | 0.4189 ± 0.0038 | 0.3693 ± 0.0047 | — |
| Structure noise | STABLE | 0.4221 ± 0.0161 | 0.2952 ± 0.0562 | 0.0136 ± 0.0022 | 0.3953 ± 0.0037 | 0.0475 ± 0.0003 | 0.1289 ± 0.0018 | — | — | — |
| Structure sparsity | BaseModel | 0.6462 ± 0.0066 | 0.4984 ± 0.0183 | 0.0055 ± 0.0023 | 0.4608 ± 0.0015 | 0.5057 ± 0.0047 | 0.1398 ± 0.0013 | 0.4501 ± 0.0045 | 0.3578 ± 0.0035 | 0.4737 ± 0.0005 |
| Structure sparsity | GraphEdit | 0.6214 ± 0.0058 | 0.5017 ± 0.0026 | 0.0137 ± 0.0024 | — | 0.4986 ± 0.0052 | — | — | — | — |
| Structure sparsity | SEGSL | 0.6481 ± 0.0064 | 0.5088 ± 0.0077 | — | 0.5736 ± 0.0038 | — | — | — | — | — |
| Structure sparsity | SUBLIME | 0.5757 ± 0.0032 | 0.4895 ± 0.0047 | 0.0146 ± 0.0025 | 0.5578 ± 0.0051 | 0.4799 ± 0.0048 | — | — | — | — |
| Structure imbalance | BaseModel | 0.6748 ± 0.0077 | 0.5091 ± 0.0045 | 0.0320 ± 0.0033 | 0.4803 ± 0.0009 | 0.5335 ± 0.0103 | 0.1705 ± 0.0027 | 0.4505 ± 0.0060 | 0.3734 ± 0.0066 | 0.4995 ± 0.0016 |

## Q3 structure degradation — Link prediction (ROC AUC)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Structure noise | BaseModel | 0.7543 ± 0.0261 | 0.7829 ± 0.0020 | 0.7879 ± 0.0014 | 0.8013 ± 0.0006 | 0.8033 ± 0.0028 | 0.7601 ± 0.0033 | 0.8075 ± 0.0018 | 0.8179 ± 0.0026 | 0.8126 ± 0.0041 |
| Structure noise | GAugLLM | 0.7708 ± 0.0228 | 0.7596 ± 0.0081 | 0.8223 ± 0.0061 | 0.8466 ± 0.0017 | 0.8679 ± 0.0046 | 0.8183 ± 0.0022 | — | — | — |
| Structure noise | GraphEdit | 0.8966 ± 0.0054 | 0.9273 ± 0.0031 | 0.9395 ± 0.0013 | 0.9276 ± 0.0012 | 0.9578 ± 0.0114 | 0.9192 ± 0.0161 | 0.9584 ± 0.0022 | 0.9769 ± 0.0002 | — |
| Structure noise | STABLE | 0.9378 ± 0.0035 | 0.9545 ± 0.0005 | 0.8223 ± 0.0121 | 0.8040 ± 0.0013 | 0.9221 ± 0.0057 | 0.8292 ± 0.0039 | — | — | — |
| Structure sparsity | BaseModel | 0.8892 ± 0.0125 | 0.9109 ± 0.0116 | 0.8964 ± 0.0029 | 0.9308 ± 0.0020 | 0.9443 ± 0.0037 | 0.8930 ± 0.0056 | 0.9508 ± 0.0039 | 0.9559 ± 0.0013 | 0.9666 ± 0.0004 |
| Structure sparsity | GraphEdit | 0.9330 ± 0.0042 | 0.9547 ± 0.0030 | 0.9439 ± 0.0090 | — | 0.9393 ± 0.0152 | — | — | — | — |
| Structure sparsity | SEGSL | 0.8847 ± 0.0158 | 0.9451 ± 0.0309 | 0.7937 ± 0.0103 | 0.9875 ± 0.0036 | 0.9390 ± 0.0040 | — | — | — | — |
| Structure sparsity | SUBLIME | 0.9363 ± 0.0070 | 0.9505 ± 0.0025 | 0.9139 ± 0.0103 | 0.9465 ± 0.0067 | 0.9531 ± 0.0064 | — | — | — | — |
| Structure imbalance | BaseModel | 0.9128 ± 0.0174 | 0.9184 ± 0.0044 | 0.9161 ± 0.0036 | 0.9488 ± 0.0009 | 0.9543 ± 0.0017 | 0.8950 ± 0.0116 | 0.9597 ± 0.0038 | — | 0.9717 ± 0.0004 |

## Q4 label degradation — Node clustering (NMI)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Label noise | BaseModel | 0.6716 ± 0.0073 | 0.4838 ± 0.0051 | 0.0135 ± 0.0021 | 0.4851 ± 0.0043 | 0.5624 ± 0.0039 | 0.1788 ± 0.0012 | 0.5054 ± 0.0021 | 0.4126 ± 0.0037 | 0.5289 ± 0.0021 |
| Label sparsity | BaseModel | 0.6920 ± 0.0012 | 0.4872 ± 0.0110 | 0.0077 ± 0.0045 | 0.4695 ± 0.0040 | 0.5235 ± 0.0033 | 0.1698 ± 0.0017 | 0.4819 ± 0.0027 | 0.3781 ± 0.0041 | — |
| Label imbalance | BaseModel | 0.6941 ± 0.0283 | 0.5135 ± 0.0095 | 0.0000 ± 0.0000 | 0.3995 ± 0.0072 | 0.0000 ± 0.0000 | 0.2711 ± 0.0041 | 0.5924 ± 0.0047 | 0.2324 ± 0.0135 | — |

## Q4 label degradation — Link prediction (ROC AUC)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Label noise | BaseModel | 0.9177 ± 0.0081 | 0.9265 ± 0.0048 | 0.9096 ± 0.0040 | 0.9430 ± 0.0017 | 0.9613 ± 0.0002 | 0.8800 ± 0.0250 | 0.9617 ± 0.0036 | — | 0.9702 ± 0.0020 |
| Label sparsity | BaseModel | 0.9177 ± 0.0081 | 0.9265 ± 0.0048 | 0.9092 ± 0.0034 | 0.9431 ± 0.0017 | 0.9611 ± 0.0004 | 0.8794 ± 0.0246 | 0.9617 ± 0.0036 | 0.9626 ± 0.0035 | — |
| Label imbalance | BaseModel | 0.9001 ± 0.0191 | 0.9301 ± 0.0137 | 0.9068 ± 0.0089 | 0.9433 ± 0.0020 | 0.9574 ± 0.0038 | 0.8855 ± 0.0084 | 0.9570 ± 0.0008 | — | — |
