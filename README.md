# What I did at Aihack Thailand 2026

In November and December 2026 I competed in Aihack Thailand, a machine learning competition for university students, with team SigmaModel. The task was to predict which customers would fail to repay an unsecured loan. 106 teams entered, 30 reached the final at Chulalongkorn University, and we finished 4th of the 30 finalist teams on the final AUC leaderboard.

In the final we were 17th on the Public leaderboard, which everyone could see during the round, and 4th on the Private one that decided the result.

<img src="images/leaderboard-final.png" width="600" alt="Final round leaderboards. SigmaModel is 17th on the Public leaderboard and 4th on the Private leaderboard. Other teams' names are covered.">

<details>
<summary>The qualifying round: 15th on Public, 13th on Private</summary>

<img src="images/leaderboard-qualifying.png" width="600" alt="Qualifying round leaderboards. SigmaModel is 15th on the Public leaderboard and 13th on the Private leaderboard. Other teams' names are covered.">

</details>

This is the story for friends who ask what I was doing all that time. You don't need to know machine learning to follow it.

**What isn't here:** the competition's data, our real code and the details of our solution. The rules keep those private. The code in this repo was written afterwards on made-up data, to show the ideas. It is not what we submitted.

## Four words you'll need

- **Model:** a program that learns patterns from past examples and gives each new case a risk score.
- **Feature:** one piece of information the model looks at, often calculated from the raw data.
- **AUC:** how well the scores put risky cases above safe ones. 0.5 is guessing and 1.0 is perfect.
- **Overfitting:** when a model memorises its examples instead of learning from them. It looks great in practice and then does worse on new cases.

## My part

I worked on one side of the team's solution: building models, testing ideas, and mixing models into files we could submit. My teammates built models of their own, and some of theirs went into my mix too.

I set the goals for my side, brought ideas and questions to test, and made decisions such as leaving out models that would have sent the data to an outside service.

Code wasn't the hard part. When something breaks today, you can search the error and usually fix it quickly. Three other things were hard: finding features that help, deciding which models to use and how much to trust each one, and not fooling ourselves with our own test scores.

## How we tested an idea

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/workflow-dark.png">
  <img alt="Workflow: one idea, test on set A, confirm on set B, add to the mix, submit. An idea with no gain at any step is dropped." src="images/workflow-light.png">
</picture>

The stories below show why these steps matter.

## What went wrong, and what we did

### 1. Good ideas that didn't help

I asked whether we could add made-up customers so the model had more to learn from. We tried it, and our test score barely moved, so we left it out. I also wanted to turn real lending rules into features. That sounded sensible, and it made the score slightly worse.

**What I learned:** an idea that makes sense is only a guess until it's tested.

### 2. The winner that was just lucky

We let the computer try dozens of changes to our features. Only one passed our first set of tests. On a second set, which we had kept aside for this, it made things worse, so we dropped it.

If you try enough things, one of them will look good by luck.

**What I learned:** choose on one set of tests and confirm on another. [Example 3](examples/03_lucky_winner.py) shows this with 50 ideas that are useless on purpose.

### 3. Our tests said yes, the leaderboard said no

We added a special rule for certain groups of customers. It passed both sets of our own tests. Then we submitted it, and the public score went down. We took it out.

It happened on a bigger scale to another team. In the qualifying round their validation score, meaning the score from their own tests, was very high. When the real results came out, they weren't among the 30 finalists. It can happen to anyone.

**What I learned:** your own tests can still be wrong, especially when the gain is tiny. [Example 1](examples/01_honest_validation.py) shows the bigger version of this problem, a model that looks perfect on rows it has already seen.

### 4. The model that went missing

We mixed several models into one answer. For some of our tests, one model's file had a slightly different name, so the program skipped it without any error. The scores we were comparing came from an incomplete mix. A review of the results caught it. We fixed the name and made the program print a warning whenever a model is missing.

**What I learned:** an error message is the easy kind of bug. The hard kind gives you a number that looks fine. [Example 4](examples/04_missing_model.py) shows both kinds.

### 5. A weaker model that made the team stronger

One new model looked better than our main one after a few runs. After more runs it turned out to be worse, so the early lead was luck. We tried it in the mix anyway, and the public score went up. My best explanation is that it made different mistakes from the others.

**What I learned:** when you mix models, a different one can be worth more than another good one. [Example 2](examples/02_blend_by_weight.py) shows how a mix can beat both of its parts.

## The last day

Near the top, scores were so close that a tiny gain could move a team up. By the final morning there was no big idea left, only small ones. We tried one more model just before uploads closed. The results were mixed, so we left it out.

For the final ranking we chose two different submissions: the mix from my side and one from a teammate. That way we weren't relying on a single answer.

## If I did it again

1. Set up honest testing on the first day, before trying to improve anything.
2. Decide how big a gain has to be before we believe it.
3. Make every program stop loudly when something is missing.
4. Look for models that are different, not only models that are strong.

## Try the examples

You need Python 3 and two common libraries.

```
pip install -r requirements.txt
python examples/01_honest_validation.py
```

All the numbers below come from made-up data. They are not competition scores.

**How the pieces fit together**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/architecture-dark.png">
  <img alt="Architecture: made-up data goes to a tree model and a linear model, their scores are put on the same scale, blended, and checked on rows never used before" src="images/architecture-light.png">
</picture>

This is the example code in this repo. It is not our competition solution.

Here is what each result means.

**1. Honest validation.** The model that memorises gets a perfect score on rows it has seen, and a much lower one on new rows. Scoring each row with a model that never saw it ("out-of-fold") gives a far more honest number.

```
model             training rows  out-of-fold  unseen rows
very cautious             0.828        0.812        0.813
balanced                  0.936        0.842        0.846
memorises                 1.000        0.842        0.844
```

**2. Mixing two models.** The mix beats both models, and it still does on rows that weren't used to choose the weight.

![Code of example 2: two models, their scores put on one scale, and the blend](images/example-blend.png)

<details>
<summary>Show the code to copy</summary>

Lines 14 to 42 of [`examples/02_blend_by_weight.py`](examples/02_blend_by_weight.py):

```python
def to_rank(scores):
    """Turn scores into positions from 0 to 1, so models share one scale."""
    return np.argsort(np.argsort(scores)) / (len(scores) - 1)


X, y = make_data(2000, seed=3)
X_choose, y_choose = make_data(10000, seed=4)
X_check, y_check = make_data(10000, seed=5)

trees = HistGradientBoostingClassifier(random_state=0).fit(X, y)
linear = LogisticRegression(max_iter=1000).fit(X, y)


def blend(rows, weight):
    a = to_rank(trees.predict_proba(rows)[:, 1])
    b = to_rank(linear.predict_proba(rows)[:, 1])
    return weight * a + (1 - weight) * b


weights = np.arange(0, 1.01, 0.1)
scores = [roc_auc_score(y_choose, blend(X_choose, w)) for w in weights]
best = weights[int(np.argmax(scores))]

print(f"weight chosen for the tree model: {best:.1f}")
print(f"{'':<14}{'rows used to choose':>21}{'rows used to check':>20}")
for name, w in [("trees only", 1.0), ("linear only", 0.0), ("blend", best)]:
    choose = roc_auc_score(y_choose, blend(X_choose, w))
    check = roc_auc_score(y_check, blend(X_check, w))
    print(f"{name:<14}{choose:>21.3f}{check:>20.3f}")
```

</details>

```
weight chosen for the tree model: 0.7
                rows used to choose  rows used to check
trees only                    0.833               0.846
linear only                   0.813               0.822
blend                         0.838               0.850
```

**3. The lucky winner.** The best of 50 useless ideas looks like progress, until a second set of rows is used to check it.

![Code of example 3: 50 useless ideas, each scored on two sets of rows](images/example-lucky-winner.png)

<details>
<summary>Show the code to copy</summary>

Lines 13 to 39 of [`examples/03_lucky_winner.py`](examples/03_lucky_winner.py):

```python
X, y = make_data(4000, seed=6)
X_first, y_first = make_data(3000, seed=7)
X_second, y_second = make_data(3000, seed=8)

model = LogisticRegression(max_iter=1000).fit(X, y)
base_first = model.decision_function(X_first)
base_second = model.decision_function(X_second)
start_first = roc_auc_score(y_first, base_first)
start_second = roc_auc_score(y_second, base_second)

rng = np.random.default_rng(0)
gains = []
for _ in range(50):
    first = base_first + 0.15 * rng.normal(size=len(y_first))
    second = base_second + 0.15 * rng.normal(size=len(y_second))
    gains.append(
        (
            roc_auc_score(y_first, first) - start_first,
            roc_auc_score(y_second, second) - start_second,
        )
    )

winner = max(gains)
print("useless ideas tried:                 50")
print(f"looked like a gain on the first set: {sum(g[0] > 0 for g in gains)}")
print(f"best idea, first set:                {winner[0]:+.4f}")
print(f"same idea, second set:               {winner[1]:+.4f}")
```

</details>

```
useless ideas tried:                 50
looked like a gain on the first set: 5
best idea, first set:                +0.0008
same idea, second set:               -0.0005
```

**4. The missing model.** The first version gives a score and says nothing. The second one stops and tells you what's wrong.

```
quiet blend, no error shown: 0.828
strict blend stops:          missing from the blend: model_c
strict blend, name fixed:    0.877
```
