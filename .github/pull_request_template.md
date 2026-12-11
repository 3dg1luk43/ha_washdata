> [!CAUTION]
> **Do not open this PR unless your linked issue already carries the `accepted` label.**
>
> WashData does not accept unsolicited code. Open an
> [issue](https://github.com/3dg1luk43/ha_washdata/issues/new/choose) first, tick "I plan to submit a
> PR", and wait for the `accepted` label so scope is agreed before you write anything.
>
> Closed automatically: PRs linking no issue (after 3 days) and PRs with this template deleted
> (at the next check, normally every 30 minutes) or unfilled (after 5 days). A PR linked to an issue that is not yet accepted waits for the
> maintainer. **Translation PRs** (only `translations/` and
> `strings.json`) are exempt from the accepted-issue requirement, but still have to fill this
> template in. GitLocalize's own PRs are exempt from both. Automation templates go to
> [washdata-automations](https://github.com/3dg1luk43/washdata-automations), not here.

Closes #<!-- must already have the `accepted` label -->

## Description

<!-- What problem does this solve, and how? -->

## Type of Change

- [ ] Bug fix
- [ ] Feature
- [ ] Refactor
- [ ] Docs
- [ ] Tests
- [ ] Performance
- [ ] UI
- [ ] Translation

## Testing

<!-- How did you verify this? Include HA version, WashData version and device type for a bug fix. -->

- [ ] `./run_tests.sh` passes
- [ ] Tests added or updated
- [ ] Manually verified

## Checklist

- [ ] The linked issue already had the `accepted` label (or this is a translation PR)
- [ ] No hardcoded UI strings - user-facing text is in `strings.json` / `translations/`
- [ ] Rebuilt panel artifacts if I touched `www/*.js` (`node devtools/build_panel.mjs`)
- [ ] Docs and CHANGELOG updated if the change is user-visible
- [ ] Breaking change? Describe it and the migration path here:

## Notes for reviewers

<!-- Anything else worth knowing. Screenshots welcome for UI changes. -->
