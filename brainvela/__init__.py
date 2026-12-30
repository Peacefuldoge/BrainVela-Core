"""Public BrainVela API. Keep legacy class identities and lazy scientific imports."""

from importlib import import_module
from importlib.util import find_spec as _find_spec, spec_from_loader
import sys

import eeg_agent as _core
from eeg_agent import __all__, __version__


def __getattr__(name):
    return getattr(_core, name)


class _CoreAlias:
    """Resolve both spellings to the same module, including existing pickle paths."""

    def find_spec(self, fullname, path=None, target=None):
        package, _, module = fullname.partition(".")
        if package not in ("brainvela", "brainvela_core") or not module or module.startswith("_"):
            return None
        if "." not in module and _find_spec("eeg_agent." + module) is not None:
            return spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        original = "eeg_agent." + module.__name__.partition(".")[2]
        sys.modules[module.__name__] = import_module(original)


# A fallback finder lets real modules such as __main__ take precedence.
sys.meta_path.append(_CoreAlias())
