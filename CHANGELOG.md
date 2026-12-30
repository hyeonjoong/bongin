# Changelog

## 0.1.1 (2026-12-30)

Fixes for wrong results. If one of the first five cases applies to a study you already opened, check that result again.

- Constant decimal values (every value 0.1 in one arm and 0.3 in the other, or the same change of 0.2 in every person) gave a p value near zero because of rounding. They are refused now, as whole numbers already were.
- A paired test on a unit inside a person, such as nights, counted one person many times. It is refused when the desk knows the person.
- `ols` could treat a covariate as a number on the open rows and as categories on the sealed rows, which is another model than the registered one. The kind is now fixed at registration.
- `spearman` accepted 5 to 9 rows, where its p value is too small. It needs 10.
- Labels such as 1_2 were read as the number 12, and a filter such as `>` silently dropped cells such as "1,200". The first is text now, the second is refused.
- `ols` refused large, close values such as dates written 20261230. It now handles them.
- `bongin report -o` replaced an existing file. It refuses now.
- `bongin seal` points out columns that are mostly numbers but hold some text, because one such cell can make a plan fail after opening.
- Clear messages instead of a Python traceback for a vault folder that cannot be made, a very large cell, plans with wrong types and `simulate` with an odd number of people.

## 0.1.0 (2026-12-30)

First release: sealing with units and strata, six tests, plan registration, a single opening with Holm correction, a hash-chained log, a Markdown report, an MCP server and a simulation of false findings.
