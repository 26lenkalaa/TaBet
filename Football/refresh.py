"""Download NFL results and rebuild the website snapshot in one command."""

import argparse
import json
from datetime import date
from pathlib import Path
from urllib.request import urlopen

from data import load_games
from export_site import build_payload, SITE_DATA

SOURCE = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seasons", nargs="+", type=int)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "res/games.csv")
    parser.add_argument("--offline", action="store_true", help="Use the saved CSV")
    parser.add_argument("--output", type=Path, default=SITE_DATA)
    args = parser.parse_args()
    try:
        if not args.offline:
            args.data.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.data.with_suffix(".download")
            try:
                with urlopen(SOURCE, timeout=60) as response:
                    temporary.write_bytes(response.read())
                load_games(temporary)  # Check before replacing a working download.
                temporary.replace(args.data)
            finally:
                temporary.unlink(missing_ok=True)
        payload = build_payload(args.data, args.seasons, args.as_of)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = args.output.with_suffix(".tmp")
        temporary_output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        temporary_output.replace(args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Wrote {args.output}. Results through {payload['results_through']}.")


if __name__ == "__main__":
    main()
