# Baseball Player Salary Prediction

Predicting the salaries of Major League Baseball players from their season and career statistics.

## Business problem

Can a machine learning model estimate how much a baseball player earns, using only their playing statistics? Such a model can help teams check whether a contract offer is in line with a player's performance.

## Data

The **Hitters** dataset from the StatLib library of Carnegie Mellon University, used in the 1988 ASA Graphics Section Poster Session. Salaries come from *Sports Illustrated* (April 20, 1987) and statistics from the *1987 Baseball Encyclopedia Update*. It covers **322 players**; 59 of them have no salary and are left out.

| Group | Columns |
|---|---|
| 1986 season | `AtBat`, `Hits`, `HmRun` (home runs), `Runs`, `RBI` (runs batted in), `Walks`, `PutOuts`, `Assists`, `Errors` |
| Career | `Years` (years in the major league), `CAtBat`, `CHits`, `CHmRun`, `CRuns`, `CRBI`, `CWalks` |
| Team | `League` and `NewLeague` (A or N; at the end of 1986 and at the start of 1987), `Division` (E or W) |
| Target | `Salary`: 1987 annual salary (thousand dollars) |

## Exploratory findings

- Salaries range from \$67.5K to \$2.46M, with a median of \$425K. The distribution is strongly right-skewed, so the models predict the **logarithm** of the salary.
- **Career statistics** are the strongest predictors (correlation with salary: career RBI 0.57, career runs 0.56, career hits 0.55). Experience matters more than one good season.

## Method

1. **Feature engineering:** career averages per season, the difference between the 1986 season and the player's own career average, batting averages and an experience flag (5 or more years).
2. **Train–test split:** 80% training (210 players), 20% test (53 players).
3. **Models:** ridge regression, random forest, gradient boosting and LightGBM, all fitted on log(salary). The tree-based models are tuned with 5-fold cross-validation on the training set.
4. **Evaluation** on the test set, in thousand dollars, compared with a simple baseline that predicts the median salary for everyone.

## Results

Test set (53 players):

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| **Gradient Boosting** | **294.3** | **146.9** | **0.52** |
| LightGBM | 325.2 | 161.8 | 0.42 |
| Random Forest | 328.7 | 151.0 | 0.40 |
| Ridge regression | 330.0 | 166.6 | 0.40 |
| Baseline (median salary) | 432.8 | 297.7 | −0.04 |

**Takeaways**

- Gradient boosting has the lowest error: the typical prediction is about \$147K off (MAE), half the error of the baseline.
- The models explain about 40–50% of the variation in salaries. The rest depends on things that are not in the data, such as negotiation, team budget or popularity.
- The test set is small (53 players), so the differences between the models are uncertain.

<img src="images/feature_importance.png" width="480" alt="Feature importance of the random forest">

## How to run

```bash
pip install -r requirements.txt
python salary_prediction.py --data data/hitters.csv          # models only
python salary_prediction.py --data data/hitters.csv --eda    # with exploratory analysis
```

The dataset is available in the [ISLR](https://www.statlearning.com/) resources. The full run takes about one minute.

## Tech stack

Python, pandas, scikit-learn, LightGBM, matplotlib
