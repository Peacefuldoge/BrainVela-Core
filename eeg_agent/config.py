"""Read both generations of environment settings without mutating the process."""

import os


def setting(name, default=None):
    """Prefer a BrainVela value, including an explicitly empty secret."""
    if name.startswith("EEG_"):
        return os.getenv("BRAINVELA_" + name[4:], os.getenv(name, default))
    return os.getenv(name, default)
