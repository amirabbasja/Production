# Local style builds

Maintain the worker in `Main_version`. Profiles change layout only. Each release
uses the same paths, identifiers, configuration reader and native libraries.
The builder never starts training, connects to the coordinator or publishes.

## Setup and commands

For notebook use, open [alter_version_helper.ipynb](alter_version_helper.ipynb).
Choose a profile or all profiles, set the optional extra-file count and seed,
then run its cells in order. Use `dry_run = True` to validate or `False`
to save a folder under `Altered_versions`, replacing the existing folder after
validation. Use the final code cell to verify it. No ZIP password is needed for
folder builds. The notebook calls
the same local builder and prefers the existing Production `.venv` Python.

Run from this Production Git checkout on Linux x86-64 with Git and Python 3.12
(the supplied native word codec is platform-specific). Install once, then build
offline. The build environment is separate from the worker environment.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-build.txt
python scripts/build_variant.py --list
python scripts/build_variant.py --profile 1 --dry-run
```

For ZIP archives and ZIP verification, set a nonempty `zip_password` in the
ignored Production `.env`. The builder reads its literal UTF-8 value without
variable interpolation. No Hub tokens or model credentials are needed.
Choose a single build or the batch command. Successful builds replace existing
archives with the same filename after verification.

```sh
python scripts/build_variant.py --profile 1
python scripts/build_variant.py --all
python scripts/build_variant.py --profile 1 --verify
python scripts/build_variant.py --all --verify
python scripts/build_variant.py --profile 4 --output-format directory
python scripts/build_variant.py --profile 4 --output-format directory --verify
python -m unittest discover -s tests -v
python3 scripts/check_version.py --base HEAD
```

Directory output saves
`Altered_versions/<profile_id>_<VERSION>_Dristributed_CNN/`, containing the full
runtime tree and build manifest. The alter notebook always uses this mode.
The CLI keeps its ZIP default for existing callers. `--verify` checks the saved
folder when combined with `--output-format directory`. Rebuilding replaces the
entire folder, including files added locally. Folder replacement is staged and
validated before moving the previous folder aside. If installation fails, the
builder restores the previous folder. If restoration itself fails, the error
reports the retained backup location.

A dry run stages, formats, checks and creates the manifest in a temporary
directory, then discards it. A batch shares one input snapshot, reports each
profile and exits nonzero if any failed. Successful releases remain available.
Rebuilding replaces the ZIP with the same name after verification. A failed
build keeps the previous archive. Do not bump the runtime version for formatting
or build tooling. Follow AGENTS.md for
runtime changes.

To include extra files, use `--extra-files N`. The builder searches
`Production/extra_files` first, then the existing
`Production/style_profiles/extraFiles` folder. Use `--extra-dir PATH` to select
a different pool. Relative paths are resolved from Production. Files in nested
folders are eligible too. Hidden files, hidden folders and common cache/build
folders are excluded. Links and special files fail the build. Requesting more
files than the eligible pool contains also fails.

```sh
python scripts/build_variant.py --profile 1 --extra-files 10 --extra-seed 42 --dry-run
python scripts/build_variant.py --profile 1 --extra-files 10 --extra-seed 42
python scripts/build_variant.py --profile 1 --extra-files 10 --extra-seed 42 --verify
python scripts/build_variant.py --all --extra-files 10 --extra-seed 42
```

Each profile gets exactly N distinct files selected without replacement. The
seed defaults to `0`. Change it to get another selection and placement. With
the same seed, profile, pool and build inputs, the extracted contents repeat.
The pool is captured once for a batch, and each profile gets its own selection.
Use the same extra-file options when verifying a release. Omitting
`--extra-files` keeps the original build behavior.

Files are distributed among the package root and its project-owned directories,
using `.extra_files` subfolders. Locations are shuffled, and directories are
used in turn before receiving more files. Source-relative paths are preserved
inside those subfolders, including duplicate basenames in different folders.
For example, `notes/example.py` could become
`src/workrunner/.extra_files/notes/example.py`. Payload bytes stay unchanged
and permissions are normalized to `0644`. Payloads are never formatted,
imported or executed. This placement prevents import shadowing and overwrites.
The helper bundle and native binary directories receive no extra files.

The build manifest records the count, seed, selection algorithm, source names,
destinations and SHA-256 hashes. Extras are also covered by the archive's
normal content verification. Both input directories stay untouched. Extra
files do not increment VERSION or change the archive name. Another selection
for the same version and profile replaces the existing release after verification.

## Profiles

| ID | Name | Target columns | Trailing comma requests expansion | Quotes |
|---|---|---:|---|---|
| 1 | standard | 100 | Yes | single |
| 2 | compact | 120 | No | single |
| 3 | descriptive | 79 | Yes | single |
| 4 | classic_double | 88 | Yes | double |
| 5 | narrow | 72 | Yes | single |
| 6 | compact_double | 100 | No | double |
| 7 | wide_double | 120 | Yes | double |
| 8 | preserve_quotes | 96 | Yes | preserve |
| 9 | compact_review | 88 | No | single |
| 10 | widescreen | 140 | No | preserve |
| 11 | narrow_double | 79 | No | double |
| 12 | wide_review | 110 | Yes | single |
| 13 | terminal | 80 | No | preserve |

Copy a file in `style_profiles` to a new numbered TOML file. Set a unique
positive integer `id` and a unique lowercase `name` starting with a letter
(letters, digits, underscores and hyphens). All positive IDs are supported, including 4 and 5. Keep IDs stable once assigned.
Set integer `line_length` (1–320) and boolean `skip_magic_trailing_comma`.
Those four keys are required. The optional `quote_style` accepts `single`
(the default), `double` or `preserve`. Other keys fail validation. Ruff can
keep a different delimiter to avoid extra escapes. Profiles leave identifiers
and configuration keys unchanged. Run the dry run and tests before releasing.
Ruff uses isolated settings, four spaces, LF and Python 3.11 syntax compatibility. Width is a wrapping
target. Ruff may keep a long literal intact.

## Contents and verification

Folder output is stored under
`Altered_versions/<id>_<VERSION>_Dristributed_CNN/`. ZIP output retains
`Alter_versions/<id>_<VERSION>_Dristributed_CNN.zip`, with files at the ZIP root. The builder copies working-tree bytes for Git-tracked runtime paths,
including uncommitted edits. Stage new source files in Git before building.
The allowlist in `scripts/variant_builder/packaging.py` includes the launchers,
README, VERSION, requirements, worker and helper code, integrity manifests
and named Linux binaries. Extend it when adding runtime assets. Git files,
developer instructions, caches, local config and unrelated files stay out.
Review tracked code, documentation and notebook metadata for embedded secrets.
A filename allowlist and checks for common notebook credentials cannot detect
every hard-coded secret.

The builder leaves the checksum-pinned upstream helper tree intact and runs
the worker's own bundle verifier. It checks native manifest hashes and compares
all nonformatted assets byte for byte. Python files and supported notebook cells
must compile and retain their syntax trees, including imports and literal
values. The comparison permits parentheses around a flat list of names in
`del`, preserving their order. Notebook schema, cell order, Markdown, metadata
and magics are checked. Cells with recognized IPython escapes stay verbatim.
Saved outputs and execution counts are cleared to avoid shipping session data.

Every build compares isolated imports, plain and encrypted config loading,
schedule boundaries, integer encoding and deterministic noise on local
fixtures. Tests also extract archives, reject changed code, check cleanup and
compare repeated builds. With the worker dependencies from
`Main_version/requirements.txt` available alongside the build dependencies,
the suite also imports the worker and compares a small CPU integer matrix
calculation across extracted packages. Minimal CI skips that optional test.
These checks do not exercise CUDA, external services or full training.
Formatting can move traceback lines and change source introspection.

Each ZIP member uses AES-256 (AE-2). The builder reads everything back before
atomically replacing the release in place. An existing release remains intact
until the new archive passes all checks. ZIP filenames are visible. Fresh encryption salts intentionally vary.
For the same checkout revision, source state, profile and tools, compare
extracted bytes and modes. Member timestamps are fixed.
`build_manifest.json` records the base Git revision, whether tracked runtime
files differ from HEAD, version, profile, tools, input hashes, output hashes
and permissions. Retain uncommitted inputs separately to reproduce a dirty
build. The manifest excludes its own hash. It is not a signature.

`--verify` rebuilds locally and compares decrypted entries, permissions,
encryption and manifest data. It allows the base revision and dirty flag to
differ so an unchanged runtime can be checked after committing. Use the same
Python patch and build tool versions. Inspect historical provenance separately.

## Run or publish later

Extract with an AES-capable reader such as 7-Zip. Preserve Unix permissions.
If the extractor drops them, restore execute permission on
`src/workrunner/bin/linux-x86_64/wr-gateway`. Place the **same external
config.json** beside `train.py` in each extracted directory. Keep any referenced
relative files in the same layout. Use the original launch commands
`python train.py`, `python train.py --login-only` or the ordered cells of
`train.ipynb`. Install worker dependencies separately. These commands can
contact external services.

To zip a saved folder, open `upload_helper.ipynb` and set `source_dir` to its
address, for example `Altered_versions/4_5_Dristributed_CNN`. Relative addresses
are resolved from Production. `source_dir` is required. The uploader never
implicitly selects Main_version. With `code_version = None`, it reads VERSION
inside the selected folder. For a folder without VERSION, supply an explicit
version string. Set the matching profile ID for the archive name and token keys.

The upload notebook zips all files and empty directories inside that chosen
folder, including hidden extra-file directories, without a wrapper directory.
It keeps the AES-256 password and ZIP naming conventions and saves the ZIP under
`Alter_versions`. It reads credentials from Production/.env. Its final cell zips
and **replaces the selected remote Space contents**. Publishing remains manual.
The prior callable name `upload_main_version` remains an alias for
`upload_directory`, with the required explicit `source_dir` argument.

## Naming review for a separate source change

No renames are applied. Preserve public aliases and keyword compatibility if
these proposals are approved. Apply them once in the shared source and follow
the runtime increment rule.

| Current name | Proposed name | References to review |
|---|---|---|
| `workrunner/S3_training.py` | `coordinator_worker.py` | Update the import in `train.py` and the builder's required path. Keep a compatibility import for external callers. Notebook cell 4 calls `train.py` indirectly. |
| `workrunner/S6_requests.py` | `submission_requests.py` | Update the relative import of `build_submission_request` in `training_protocol.py`. No notebook path directly names this module. |
| `S5` in `config.resolve_S3_settings` | `protocol_override` | Preserve the old keyword for callers. Review `login_config.py`, `S3_training.py` and `train.py`. This parameter selects a protocol, not a config key. |
| `customEncoder` and `customDecoder` in `string_codec.py` | `encode_length_prefixed_text` and `decode_length_prefixed_text` | Review imports in `paths.py`, `stream_digest.py` and `vpn.py`. Preserve the wire format. |

Keep the public config sections `version`, `mode`, `official_source`, `device`,
`training`, `S3`, `node`, `vpn`, `side_job`, `trainer_name` and `telegram`.
The notebook locates `train.py` and `src/workrunner` in cell 1, reads
`requirements.txt` in cell 2 and uses the config and VPN imports in cell 3.
The benchmark tools depend on `workrunner.native_cuda`, `native_text_codec`,
`protocol`, `training_protocol` and `training_work`. Preserve
`src/work_helpers/python` and the platform-specific binary paths.
