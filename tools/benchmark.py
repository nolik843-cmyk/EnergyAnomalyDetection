import argparse
from pathlib import Path
import json

import pandas as pd

from energy import Config, analyze
from energy.core import AVAILABLE_METHODS
from energy.csvio import read_csv
from energy.demo import synthetic_demo


def main(output):
    root = Path(__file__).resolve().parents[1]
    output.mkdir(parents=True, exist_ok=True)
    baseline = Config()
    experiments = [
        ("uci_real_baseline", read_csv((root / "data/uci235_excerpt.csv").read_bytes(), ","), None, baseline),
        ("synthetic_baseline", synthetic_demo(), "label", baseline),
        ("synthetic_variant", synthetic_demo(), "label",
         Config(contamination=.035, neighbors=35, trees=150, z_threshold=2.5)),
    ]
    comparisons, quality, agreement = [], [], []
    for name, frame, label, config in experiments:
        result = analyze(frame, methods=AVAILABLE_METHODS, label=label, config=config)
        parameters = result.comparison["parameters"].map(
            lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True))
        comparisons.extend(result.comparison.assign(experiment=name, parameters=parameters).to_dict("records"))
        quality.extend(result.quality.assign(experiment=name).to_dict("records"))
        agreement.extend(result.agreement.assign(experiment=name).to_dict("records"))
    for filename, records in [("comparison", comparisons), ("quality", quality), ("agreement", agreement)]:
        pd.DataFrame(records).to_csv(output / f"{filename}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("reports"))
    main(parser.parse_args().output)
