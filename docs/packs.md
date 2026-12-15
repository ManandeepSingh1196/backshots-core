# Market packs

A pack holds the settings that are true for everyone trading one market. A run config names it with `market.pack`, and its values become the "pack" layer: above the engine defaults, below your config file and `--set`.

## Format

A folder:

```
pack.toml       required
calendar.toml   optional: the keys of [market.calendar] (tz, sessions, weekdays, holidays, half_days)
SOURCES.md      required by `bt packs check`: where the values come from
```

`pack.toml`:

```toml
[pack]
name = "example"
version = "1.2.0"              # semver
base_currency = "USD"          # optional; becomes run.base_currency
markets = ["XNYS"]
last_reviewed = 2025-01-31     # a TOML date
maintainers = ["someone"]
```

`name` may only use letters, digits, `_`, `.` and `-`. An unknown key in `[pack]` is a config error. A pack can't set `market.pack`.

Other `*.toml` files (`charges.toml`, `tax.toml`, `contracts.toml`) are allowed, copied and hashed with the pack, but nothing reads them yet.

## Finding a pack

- A ref with `/` or `\`, or starting with `.` or `~`, is a folder (relative to the current directory).
- Anything else is the name of an installed pack: an entry point in the group `backshots.packs` whose value is an importable package. The pack folder is that package's directory.

## In a run

`market.pack` can be in the config file or given with `--set`; it works for every command. Loading replaces it with `market.pack_id` (`name version sha256:...`), which is saved in the run's `config.toml` and hashed. Change one byte of a pack file and the run hash changes. `bt run` also copies the pack's files to `pack/` in the run folder. A saved `config.toml` has `pack_id` but no `pack`, so it loads without the pack and gives the same hash. `sources.json` says `pack` for the values the pack set.

## Commands

- `bt packs list`: installed packs, with version and folder.
- `bt packs show <ref>`: metadata, files, and the config values the pack sets.
- `bt packs check [<ref>...]`: required keys and types, semver, `last_reviewed`, that the calendar builds, and that `SOURCES.md` exists. No refs checks every installed pack. Exit 1 if any problem.

A table-valued `--set`, such as `--set 'market={pack="./mine"}'`, replaces the whole `[market]` table, so it drops what an earlier layer put there, including the pack's calendar. Set single keys (`--set market.pack=./mine`) instead.
