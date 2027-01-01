# BrainVela 0.6 migration

Pair Core v0.6.0 and Studio v0.6.0 with Knowledge v0.6.0. After tags are published, [start from Core](../README.md) and let its launcher clone matching components. For an editable installation, activate a clean Python 3.11–3.13 environment in the parent directory and run the following commands.

```bash
git clone https://github.com/Peacefuldoge/BrainVela-Core.git
git clone https://github.com/Peacefuldoge/BrainVela-Studio.git
git clone https://github.com/Peacefuldoge/BrainVela-Knowledge.git
python -m pip install -e "./BrainVela-Core[agent]" -e "./BrainVela-Studio[all]" -e ./BrainVela-Knowledge
brainvela --offline --setup-only
brainvela
```

| Earlier distribution | New distribution | Preferred import | Legacy import |
| --- | --- | --- | --- |
| eeg-agent-core | brainvela-core | brainvela or brainvela_core | eeg_agent |
| eeg-agent-ui | brainvela-studio | brainvela_studio | eeg_agent_ui |
| eeg-agent-rag | brainvela-knowledge | brainvela_knowledge | eeg_agent_rag |

Update dependency declarations and editable paths together. Keep older distributions in a separate environment because both generations supply the legacy import paths. For a checkout with an existing origin, use `git remote set-url origin https://github.com/Peacefuldoge/BrainVela-Core.git` in Core and the corresponding new URL in each companion repository. A working tree can keep its original directory name.

The commands `python -m brainvela`, `python -m brainvela_core`, `brainvela` and `brainvela-workbench` share the same launcher with `python -m eeg_agent` and `eeg-agent-workbench`. The Studio package provides `brainvela-run`, `brainvela-chat` and `brainvela-web`. The old monolith's `eeg_agent.cli` moved to the Studio batch CLI.

Set `BRAINVELA_DATA_ROOT` and `BRAINVELA_OUTPUT_ROOT` to the same absolute directories used by the previous workbench to reuse recordings and saved results. Explicit arguments take priority, followed by `BRAINVELA_*` and then the legacy `EEG_*` variables. The vLLM server, weights and recording files need no conversion. Existing metadata schema IDs retain the `org.eeg-agent` prefix. Back up active SQLite checkpoints before changing graph versions.
