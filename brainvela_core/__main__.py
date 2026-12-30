"""Start the optional workbench only when explicitly invoked."""

from .workbench_launcher import main

if __name__ == "__main__":
    raise SystemExit(main())
