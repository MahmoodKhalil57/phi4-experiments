# HYPOTHESIS: <short name>

**Date pre-registered:** YYYY-MM-DD
**Author:** <name>
**Status:** ☐ pre-registered ☐ dev tested ☐ test tested ☐ concluded

## The Claim

One sentence stating what you expect to happen.

## The Modification

Exact code-level change. Should fit in one paragraph.

## Metrics (committed before running)

Primary metric:
- <metric name>: <expected direction — "will increase", "no change", "will decrease">

Secondary metrics:
- <name>: <expected direction>

Effect size threshold:
- **Pass**: primary metric changes by >X, with effect size outside baseline 95% CI
- **Reject**: primary metric changes by <Y or opposite direction
- **Null**: primary metric within baseline CI

## Decision Rule

BEFORE running on test split, state:
- What result would make you accept?
- What result would make you reject?
- What result would be "null" (change had no measurable effect)?

## Expected Outcome

Your best guess of what will happen, ON THE RECORD.

## Test Run Result (filled in AFTER ONE test run only)

- Primary: <value>
- Secondary: <value>
- Noise floor comparison: <in-CI / above-CI / below-CI>

## Conclusion

Based on the decision rule above, the hypothesis is: <ACCEPTED / REJECTED / NULL>.

If the result surprised you, explain why. DO NOT retroactively modify the decision rule.
