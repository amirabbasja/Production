Implement a reproducible Python build system in the existing Production repository. I want to maintain one working implementation and generate multiple clearly labeled style variants from it. Every variant should perform the same computation and expose the same runtime behavior.

IMPORTANT: Do not change Main_Version itself directly
IMPORTANT: I want all versions be able to accept the same config file

1. Inspect the repository first
Read the repository instructions, including both AGENTS.md files. Inspect Main_version, the existing packages in Alter_versions, the upload notebook, tests, version checks, and CI. Identify which filenames, imports, configuration keys, and entry points other tools depend on. Preserve the existing workflow wherever possible.
2. Use this proposed structure
Production/
├── Main_version/
├── style_profiles/
│   ├── 01_standard.toml
│   ├── 02_compact.toml
│   └── 03_descriptive.toml
├── scripts/
│   ├── build_variant.py
│   ├── check_version.py
│   └── variant_builder/
│       ├── profiles.py
│       ├── formatting.py
│       ├── validation.py
│       └── packaging.py
├── tests/
│   ├── test_profiles.py
│   ├── test_variant_equivalence.py
│   └── test_packaging.py
├── Alter_versions/
├── tools/
└── upload_helper.ipynb
Adapt this layout to existing conventions. Preserve unrelated files and existing tests.
3. Define readable style profiles
Use TOML for profile settings. Give each profile a stable numeric ID, a descriptive name, and documented formatting choices. Check existing IDs for conflicts.
- Standard preserves the project's usual conventions.
- Compact uses a wider line limit where that improves readability.
- Descriptive favors shorter lines and expanded multiline expressions.
Use Ruff for supported formatting options. Reject unsupported settings with a clear error. Keep formatting consistent within each profile.

Review unclear variable and module names separately. Propose meaningful, accurate replacements and identify affected imports, notebook cells, and path references. Apply approved naming improvements consistently in the shared source. Keep filenames and identifiers stable across builds so maintainers can trace every package back to the same implementation. Preserve accurate descriptions of what the software does.
4. Automate the build in Python
Astra can help design profiles and write the implementation. Every subsequent build must run locally without an LLM, API key, or network-based code generation.

The builder should:
1. Load and validate one selected profile or all profiles.
2. Read the authoritative version from Main_version/VERSION.
3. Copy the required source files into an isolated temporary directory.
4. Apply the selected formatting to supported Python files and notebook code cells. Preserve notebook magics, Markdown, and metadata.
5. Validate the staged copy against the original.
6. Package only variants that pass the required checks.
7. Record the source revision, code version, profile ID, and tool versions in a build manifest.
8. Clean up temporary files and report the result for each profile.
Never modify Main_version during a build. Exclude secrets, caches, Git metadata, and unrelated local files. Preserve the existing archive naming and password-handling conventions. Never print credentials or overwrite an existing release silently.
5. Preserve behavior and verify it
Keep arithmetic, numerical precision, algorithms, GPU kernels, execution order, networking, configuration, public APIs, and launch commands unchanged. Preserve the CLI and notebook entry points.

Add automated checks for:
- Profile validation and duplicate IDs.
- Python syntax, imports, and notebook integrity.
- Equivalent results on fixed local test inputs.
- Successful archive extraction and expected package contents.
- An unchanged source directory after successful and failed builds.
- Reproducible extracted contents for repeated builds using the same source, profile, and tool versions.
Use local fixtures or mocks for external services. Clearly report any checks that require unavailable GPU hardware or infrastructure. Do not upload packages, contact a live coordinator, or launch production workloads during testing.
6. Provide a simple command line
Support commands equivalent to these from Production:
python scripts/build_variant.py --list
python scripts/build_variant.py --profile 1 --dry-run
python scripts/build_variant.py --profile 1
python scripts/build_variant.py --all
Document setup, dependencies, supported profile settings, how to add a profile, and how to verify a generated package.
7. Finish and report
Implement the changes, run the relevant tests and repository version check, and follow the existing version increment rules. Report the files changed, commands tested, generated packages, and any limitations. Distinguish verified behavior from assumptions. Leave publishing and deployment to me.