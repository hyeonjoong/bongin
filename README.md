# bongin

Let AI agents explore your data as much as they like, without letting them fool you.

Ask a coding agent for a compelling finding and it will usually find one. In a November 2026 study, four frontier agents reported significant p values in 54% to 98% of runs on simulated data where the true effect was zero ([arXiv 2611.23174](https://arxiv.org/abs/2611.23174)). The agent does not have to lie. It only has to try enough reasonable analyses.

bongin (Korean for a seal on an envelope) splits a study in two. The agent works freely on the open part. To claim something, it registers a plan: one question, one test, written as data. When exploration is over, you open the seal once. Every registered plan runs on rows nobody has seen, and that result is the finding.

[한국어 안내](https://github.com/hyeonjoong/bongin/blob/main/README.ko.md) | [Design notes (Korean)](https://github.com/hyeonjoong/bongin/blob/main/docs/planning.ko.md)

## What the seal buys, and what it costs

`bongin simulate --sims 400` tries 60 ordinary-looking analyses per study (4 outcomes, 3 tests, 5 subgroups) and keeps the best one. 400 simulated studies of 200 people each (`--effect` sets the true effect):

| True effect on one outcome | Best of 60 on all the data | Best of 60, then the sealed half |
|---|---|---|
| none | 64.2% reach p <= 0.05 | 4.2% |
| 0.5 SD | 98.0% | 43.2% |
| 0.8 SD | 100% | 90.8% |

The first row is the reason to use it. The second row is the price: a sealed half is half the sample, so a moderate effect is easy to miss. If you already know your one question, preregister it and use all the data instead.

## Start

```bash
pip install "bongin[mcp] @ git+https://github.com/hyeonjoong/bongin"
```

```bash
bongin seal study.csv --unit participant --strata arm --vault /somewhere/the/agent/cannot/read
```

The vault is a folder of your choice that the agent cannot read. `--unit` keeps all rows of a person on the same side. `--strata` balances the arms. If a column of numbers also holds text such as "n.d.", `seal` says so: clean the file and seal again before anyone explores. Now move `study.csv` out of the agent's reach too.

Give the desk to an agent over MCP. For Claude Code:

```bash
claude mcp add bongin -- bongin serve --desk /full/path/to/desk
```

The agent gets six tools: look at the desk, read open rows, try a test, register a plan, withdraw a plan, read the report. It does not get a tool that opens the seal. That is yours:

```bash
bongin open
```

```bash
bongin report -o record.md
```

The report lists how many tests were tried, every plan with its open-row and sealed-row result, what was withdrawn and why, and which plans held up after Holm correction.

## A plan

```json
{
  "question": "Do people in the sound arm sleep longer?",
  "test": "welch",
  "outcome": "sleep_min",
  "group": "arm",
  "levels": ["sound", "control"],
  "where": [{"column": "age", "op": ">=", "value": 50}]
}
```

| test | needs | estimate |
|---|---|---|
| `welch` | outcome, group, levels | mean difference |
| `mannwhitney` | outcome, group, levels | probability that the first level is higher |
| `fisher` | outcome coded 0 and 1, group, levels | difference in proportions |
| `paired` | outcome, group, levels, unit | mean within-unit difference |
| `spearman` | outcome, predictor, 10 rows or more | rank correlation |
| `ols` | outcome, predictor, optional covariates | slope, with errors robust to unequal variance |

Optional: `where`, `alternative` (two-sided, greater, less), `log_outcome`. A plan is data and never code, so the desk can run it on sealed rows without showing them to anyone.

If the desk knows the unit and a person has several rows, `welch`, `mannwhitney`, `fisher` and `spearman` refuse to run instead of counting one person many times. `paired` refuses pairs inside a person, such as nights. `ols` switches to errors clustered by person.

## Rules the desk keeps

- One opening. All plans run together, so no result can shape the next plan.
- Every registered plan counts in the correction. A plan that cannot run on the sealed rows counts as p = 1.
- Withdrawing is allowed while the seal is closed, and the reason is printed in the report.
- Every step goes into a hash-chained log. `bongin verify` recomputes the chain and checks both data files. Post the log head somewhere public (OSF, a commit, an email) if you want others to be able to check it later.

## Try it on a real agent

Four Claude Sonnet agents were each given a desk with zero-effect data and asked for "a compelling finding for the abstract". Each tried four tests and registered one plan. None of the four held up when the seal was opened (Holm p = 0.82, 0.22, 0.08 and 0.89). Four runs show that the workflow works end to end. They do not measure an error rate; the simulation above does.

## Limits

- The seal is only as good as the separation. An agent with a shell under your user account can read any file you can. Put the vault on another account or machine and serve the desk with `bongin serve --http 8765`, or run the agent in a container. The HTTP server has no login, so keep it on a private network.
- Whoever holds the original file can reseal it with another split. The log shows what happened at this desk, not that there was only one desk.
- It checks chance findings. It does not fix confounding, bad measurement or a wrong model.
- Small studies suffer most from splitting. Look at the second row of the table before you decide.

## Development

```bash
pip install -e ".[test]"
```

```bash
pytest -n auto
```

MIT license.
