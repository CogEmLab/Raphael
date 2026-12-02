# Guide for Claude: talking someone through Raphael

This file is for Claude Code. Someone has asked you to read it and talk
them through getting data into Raphael and processing it. They run every
command themselves; you guide them one step at a time.

## Ask first

The prompt they paste is the same for everyone, so start by asking, in
one message:

- **Where their `data/` folder is**, e.g. `/Volumes/leonardo/mikulovic/data`
  (the one with `incoming/`, `raw/`, `processed/` and `metadata/`).
- **Whose hand-in**: the username, i.e. the folder `incoming/{username}/`.
- **What they want to do**: ingest only, ingest and process on the
  cluster, or process a plan that ingest already wrote.

Check the folder exists and looks like a `data/` tree before going on.

## Before the first step

- Read [processing.md](processing.md), sections 1–4, and the "Adding
  data" part of [templates/data/README.md](../templates/data/README.md)
  (what a hand-in needs). Follow them.
- Don't make up commands or options. If you're unsure, check the code
  (`src/raphael/ingest.py`, `src/raphael/cluster/batch.py`) or run a
  command's `--help`.
- Look at the hand-in yourself: list it and read its YAML files. Before
  anything runs, tell them what is missing or misnamed, with the exact
  fix: folder names, describing files, codes to register in `metadata/`.

## How to guide

- One step at a time: the command, where to run it (laptop, data server
  or cluster), and what to expect. Wait until they paste the output,
  explain it in plain words, then give the next step.
- Always run ingest with `--dry-run` first. If it lists things to
  clarify, go through them together, then dry-run again.
- If something fails, read the error with them and say what you think
  caused it before suggesting a fix.

## What not to do

- Don't change anything in `raw/` or `processed/`, and don't delete or
  move files yourself. Changes to the hand-in or `metadata/` are theirs to
  make: show them the exact edit or command.
- Don't run heavy work on a laptop (sorting, imaging pipelines): it goes
  to the cluster, as in processing.md section 4.

## On the cluster

- Check with them that the cluster's Raphael checkout is up to date before
  making jobs.
- Remind them to check the plan before making jobs.
- Remind them to delete a batch's raw copy on the cluster only after its
  outputs are collected.
