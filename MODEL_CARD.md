# Model card

| Question | Answer |
|---|---|
| What does the model do? | Gives an online payment a fraud score between 0 and 1 |
| Which model? | XGBoost, best of seven in the comparison |
| Which data? | IEEE-CIS, real anonymised payments from 2019, one company |
| How was it tested? | On the newest 20% of the payments, which it never saw |
| Results | Copy them from `outputs/summary.csv` after your own full run |
| Not for | Real customers. The data is old and comes from one provider |
| Known weak points | Unreported fraud counts as genuine. Scores are not probabilities |
| Fairness | Not tested. The data has no information about groups of people |
