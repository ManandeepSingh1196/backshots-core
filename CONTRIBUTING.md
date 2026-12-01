# Contributing

Thanks for wanting to help. backshots started as a crypto backtester, and the next step is to make it work for other markets too: stocks, futures, options and commodities. I'm hoping most of that comes from people who trade those markets and know their rules better than I do.

## Getting set up

You'll need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/<you>/backshots-core
cd backshots-core
uv sync
scripts/install-hooks.sh   # runs ruff on every commit
scripts/check.sh           # format, lint, pyright strict, tests
```

`scripts/check.sh` takes a couple of minutes. CI runs the same script on Python 3.12 and 3.13 for every PR, and a PR can't merge until both pass.

## Finding something to work on

[ROADMAP.md](ROADMAP.md) lists what's planned, in order, and what each piece depends on. Phase 0 is where to start, because everything after it builds on it.

Before you start, comment on the issue to say you're taking it, so two people don't end up building the same thing. If there's no issue for what you want to do, open one first.

For anything bigger than a small fix, describe your plan in the issue or a draft PR before you write much code. [docs/multi-market.md](docs/multi-market.md) has the design the new markets are meant to follow, and [docs/architecture.md](docs/architecture.md) explains how the engine fits together. If your plan needs to go against either of them, say so early. That's fine, but it's easier to talk it through before the code exists.

## Rules

These matter more than anything else here, because people will make money decisions based on what this engine tells them.

- Nothing may let a strategy see data after the bar that just closed.
- Tests for anything involving money (fills, fees, margin, tax) compare against numbers worked out by hand, and the working goes in the test or next to it. Never copy the engine's own output into a test as the expected value.
- A crypto config that works today must give exactly the same results and the same run hash after your change. If a new setting is at its default, it shouldn't show up in the saved config.
- Tests don't touch the network, and no data files get committed. Use small synthetic fixtures.
- Don't loosen a test to get it passing. If you think a test is wrong, explain why in the PR and fix it in its own commit.
- Public interfaces stay stable. If you need to change a public function, class or config key, raise it in the issue first.

## Market and tax rules

The engine itself stays country-neutral. It knows how to apply a fee schedule, a trading calendar or a set of tax rules, but it doesn't ship the rules of any one country or exchange.

Rules for a specific market go in a plugin: a separate package or a local folder that the config points to. [docs/multi-market.md](docs/multi-market.md) explains the format. If you write one, every rate and rule needs the date it took effect and a link to where it comes from, and a rate change gets a test on each side of the date.

None of this is tax or investment advice. The engine applies whatever rules it's given, and you're responsible for checking them for your own situation.

## Pull requests

- Keep each PR to one thing. Smaller PRs get reviewed faster.
- Fill in the checklist in the PR template.
- CodeRabbit reviews every PR automatically. Treat its comments as suggestions, and reply if you disagree.
- I review and merge everything myself, so it may take a few days.

If you're reporting a bug, attach the run's `config.toml` and `meta.json`. Between them they pin down the code version and the data that was used.
