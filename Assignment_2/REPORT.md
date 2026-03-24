# Task 1
Metric|Greedy|Reference|
|---|---|---|
WER|13.15%|~10.4%|
CER|4.71%|~3.5%|

Values are above the reference, which is caused by greedy decoding and small size of acoustic model, trained only on 100 hours.

# Task 2
|Beam Width|Avg Time (s)| Avg WER (%)|Avg CER (%)|
|---|---|---|---|
|1|2.0|13.16|4.70|
|3|2.1|12.96|4.66|
|10|2.6|12.89|4.63|
|50|6.0|12.95|4.64|

![alt text](./images/beam.png)

In conclusion beam search provides slight improvement over greedy decoding. But with increasing width of beam computational complexity also increases. Best configuration is beam_width=10.

# Task 3
