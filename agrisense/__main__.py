"""Interface en ligne de commande : ``python -m agrisense run`` ou ``python -m agrisense ask``."""
from __future__ import annotations

import argparse
import json
import logging

from .config import DASHBOARD_DIR


def main() -> None:
    parser = argparse.ArgumentParser(prog="agrisense", description="AgriSense AI - prototype")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="télécharge les données, calcule les indicateurs et le tableau de bord")
    run.add_argument("--end", help="date de fin AAAA-MM-JJ (défaut : aujourd'hui)")
    ask = sub.add_parser("ask", help="pose une question à l'assistant agronomique")
    ask.add_argument("question", nargs="+")
    diag = sub.add_parser("diagnose", help="diagnostic d'une photo de feuille ou de fruit (YOLO / RT-DETR)")
    diag.add_argument("image")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "run":
        from .pipeline import run as run_pipeline

        s = run_pipeline(args.end)
        print(json.dumps(s["coop"], ensure_ascii=False, indent=2))
    elif args.cmd == "ask":
        from .assistant import answer

        state_file = DASHBOARD_DIR / "data" / "parcels_state.json"
        parcels = None
        if state_file.exists():
            parcels = {int(k): v for k, v in json.loads(state_file.read_text(encoding="utf-8")).items()}
        print(answer(" ".join(args.question), parcels)["text"])
    elif args.cmd == "diagnose":
        from .vision import diagnose

        print(json.dumps(diagnose(args.image), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
