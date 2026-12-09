# Handoff verification

- All 28 regression tests pass in the local environment.
- Full schema validation passes for all 500 processed objects.
- Dataset archive SHA-256 matches the original validated GPU delivery.
- Frozen identities, split metadata, and per-file hashes are checked by `scripts/verify_handoff_data.py`.
- Repository text was scanned for private-key headers, GitHub token patterns, and AWS access-key patterns; no matches were found.
- New documentation and repository source text contain no Chinese prose.
- No held-out semantic metrics were evaluated during packaging.

Run `python scripts/verify_handoff_data.py` after extraction for the complete identity/hash audit. Checksums for the three release archives are recorded in `SHA256SUMS.json`.
