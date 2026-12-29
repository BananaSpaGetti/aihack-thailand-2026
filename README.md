# What I did at Aihack Thailand 2026

In November and December 2026 I competed in Aihack Thailand, a machine learning competition for university students, with team SigmaModel. The task was to predict which customers would fail to repay an unsecured loan. 106 teams entered and 30 reached the final at Chulalongkorn University.

During the final we were 17th on the leaderboard everyone could see. When the real results opened, we were 4th. This is the story of that gap.

<img src="images/leaderboard-final.png" width="600" alt="Final round leaderboards. SigmaModel is 17th on the Public leaderboard and 4th on the Private leaderboard. Other teams' names are covered.">

<details>
<summary>The qualifying round: 15th on Public, 13th on Private</summary>

<img src="images/leaderboard-qualifying.png" width="600" alt="Qualifying round leaderboards. SigmaModel is 15th on the Public leaderboard and 13th on the Private leaderboard. Other teams' names are covered.">

</details>

This page is for friends who ask what I was doing all that time. You don't need to know machine learning to follow it.

**What isn't here:** the competition's data, our real code, and the details of our features and our mix. The rules keep the organiser's information private. The code in this repo was written afterwards on made-up data, to show the ideas. It is not what we submitted.

## The words you'll need

- **Model:** a program that learns patterns from past examples and gives each new case a risk score.
- **Feature:** one piece of information the model looks at, often calculated from the raw data.
- **AUC:** how well the scores put risky cases above safe ones. 0.5 is guessing and 1.0 is perfect.
- **Overfitting:** when a model memorises its examples instead of learning from them. It looks great in practice and then does worse on new cases.
- **Validation:** testing yourself. You hide some rows where you know the answer, and score your model on them.
- **Public and private leaderboard:** the public one shows scores while you compete. The private one uses different rows, stays hidden until the end, and decides the final rank.

## My part

I worked on one side of the team's solution: building models, testing ideas, and mixing models into files we could submit. I set the goals, brought ideas and questions to test, and made the calls, such as judging by our own validation first and leaving out models that would have sent the data to an outside service. AI tools wrote and ran much of the code on my side.

My teammates built models of their own. [James](https://github.com/jamesTumarai), a close friend, made a set of models that became a big part of our final result, and we swapped files all the way through. That story is below.

## Getting ready

We registered on 13 October, about three and a half weeks before the first round, and I started practising the same day.

- **Practice data:** public loan and credit datasets, and past Kaggle competitions with the same kind of question.
- **Blind rehearsals:** I hid the answers from myself, went through a whole competition from start to finish, and only then checked the score.
- **A small private contest:** in early November I set one up on Kaggle for four friends, so we could practise together.
- **A plan before the data:** when the first round opened on 7 November, I wrote down how we would test ideas before downloading anything.

## The first round: 13th place

We started with a common way of testing, and on the second day found that it was too kind to us. It said some changes helped when they didn't. So we switched to hiding 20% of the rows, many times over, and trusting only what held up there.

Our usual models soon stopped improving, however we tuned them. What moved the score was a different kind of model, one that had already learned from a huge number of other tables before it saw ours. Two of those gave us our two biggest jumps.

We finished 13th of 102 on the private leaderboard and reached the final. The team at the top of the public one didn't.

## Between the rounds

I wrote up what had worked and what hadn't, and turned it into a guide for the final. At the end of November I did one more blind rehearsal, on another public credit dataset. We also prepared for the quiz that was part of the final.

## How we tested an idea

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/workflow-dark.png">
  <img alt="Workflow: one idea, test on set A, confirm on set B, add to the mix, submit. An idea with no gain at any step is dropped." src="images/workflow-light.png">
</picture>

In the final we had three days, 8 to 10 December. On the first evening I decided that our own validation came first and the public leaderboard second.

## From 17th to 4th

The public leaderboard is tempting. You see a number go up and want to keep whatever caused it. But it covers only some of the rows, so part of every score is luck.

After the competition, the site showed the private score of every file we had sent in. So I could go back and see who had been right when our own tests and the public leaderboard disagreed. Three times stood out.

- **Which mix to build on.** My tests preferred one mix, and the public leaderboard preferred an older one. I built on my tests' favourite. The private scores agreed with my tests.
- **Averaging two finished files.** We tried averaging one of my files, which already had James's models in it, with James's own file. My tests said it was worse, and the public leaderboard said it was better. On the private rows it was worse, and so was every other mix of that kind we tried.
- **A special rule.** My tests liked it and the public leaderboard didn't. On the private rows it made almost no difference, so neither was really right.

On the last morning I changed which of my files would count, about two hours before the deadline, to the best of the ones we had finished testing. It gave us 4th place. The file I had ticked before would have left us around 7th.

When the private results opened we had climbed 13 places, the biggest climb of the 30 teams. Our score held up, and it fell less than almost every other team's. The team that led the public leaderboard finished 20th.

Testing isn't the whole story. We climbed mostly because other teams' scores fell more than ours, and our best public file would have come 4th too. I think ours held because we had tested carefully all the way through, but I can't prove that, and there is always some luck.

[Example 5](examples/05_public_or_private.py) shows the general idea on made-up data.

## What raised our score

- **Better features.** In the final, the biggest gain on my side came from features, not from cleverer models. I can't describe them here, because they come from the organiser's data.
- **Models that had already learned from other tables.** They worked well next to the usual ones.
- **Mixing models that think differently.** No single model was as good as the mix.
- **James's models.** On the last day they gave my mix its biggest jump on the public leaderboard.

All four still helped on the private rows, so they weren't just luck on the public ones.

## What James and I gave each other

We swapped files in both rounds, and both of our scores went up because of it in the final.

**In the first round** I sent James my test sets, and James sent me the code for their best model. I ran it on my faster PC, ten times on ten different splits. It was a good model, but it made my mix a little worse every time, so I left it out. A good model doesn't always help a mix.

**In the final** I sent James my work: code, predictions and test sets. Their best file used mine as its base, and adding their own models made it better than mine had been alone.

On the last morning James sent me theirs, a set of more than a hundred models. Many were neural networks. I had tried several of those myself in the final, and every one had made my mix worse. James had got them to work, and they ranked customers quite differently from mine. When I added them, our public score made its biggest jump of the day. They carry almost half of the weight in the final file from my side, and our second pick was James's own file. The private scores say the gain was real. Without James's models we would probably have finished around 6th or 7th instead of 4th.

**We both got something wrong.** We had tested in different ways. I hid 20% of the rows and trained on the rest. James used ten rounds and hid 10% each time. Both are good methods, but they don't mix. James's models had learned from more rows than mine, and their blend had been tuned on rows I was using as my test. So on my tests, James's models seemed to help about twice as much as they really did.

- James trusted that number at first and gave their own models more than half of the weight. The public leaderboard showed no gain, so they cut it to about a quarter, and the score went up. The private scores later showed that both versions had helped, so James's models were better than the public leaderboard made them look.
- I had tuned my own mix on some of my test rows too, so my numbers were a little too kind as well. Then I tried to build one of James's kinds of model myself that same morning, and mine failed.

**What we learned:** before you join two people's work, agree on one split of the data, so that both are measured with the same ruler.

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

**What I learned:** your own tests can still be wrong, especially when the gain is tiny. The private scores later showed that the rule had made almost no difference at all. [Example 1](examples/01_honest_validation.py) shows the bigger version of this problem, a model that looks perfect on rows it has already seen.

### 4. The model that went missing

We mixed several models into one answer. For some of our tests, one model's file had a slightly different name, so the program skipped it without any error. The scores we were comparing came from an incomplete mix. A review of the results caught it. We fixed the name and made the program print a warning whenever a model is missing.

**What I learned:** an error message is the easy kind of bug. The hard kind gives you a number that looks fine. [Example 4](examples/04_missing_model.py) shows both kinds.

### 5. A weaker model that made the team stronger

One new model looked better than our main one after a few runs. After more runs it turned out to be worse, so the early lead was luck. We tried it in the mix anyway, and the public score went up. The private score went up too. My best explanation is that it made different mistakes from the others.

**What I learned:** when you mix models, a different one can be worth more than another good one. [Example 2](examples/02_blend_by_weight.py) shows how a mix can beat both of its parts.

## If I did it again

1. Set up honest testing on the first day, before trying to improve anything.
2. Agree on one split of the data with the whole team.
3. Decide how big a gain has to be before we believe it.
4. Make every program stop loudly when something is missing.
5. Look for models that are different, not only models that are strong.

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

**5. Public or private.** A made-up team has 120 files. The public leaderboard scores them on a small set of rows, and the team's own tests use a larger one. The public favourite falls further and ends up lower on the private leaderboard. It's the general idea, not a replay of our final. These are averages over 20 tries.

```
file chosen by   score when chosen  private score  place out of 120
public                       0.878          0.861                24
own tests                    0.869          0.863                16
```
