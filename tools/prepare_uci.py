import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def prepare(archive, output, start, days):
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(days=days)
    excerpts = []
    with ZipFile(archive) as dataset, dataset.open("household_power_consumption.txt") as raw:
        for chunk in pd.read_csv(raw, sep=";", usecols=["Date", "Time", "Global_active_power"],
                                 dtype="string", na_values=["?"], chunksize=100_000):
            timestamp = pd.to_datetime(chunk["Date"] + " " + chunk["Time"],
                                       format="%d/%m/%Y %H:%M:%S")
            keep = timestamp.ge(start) & timestamp.lt(end)
            if keep.any():
                excerpts.append(pd.DataFrame({
                    "timestamp": timestamp[keep],
                    "value": chunk.loc[keep, "Global_active_power"],
                }))
    if not excerpts:
        raise ValueError("В выбранном диапазоне нет записей UCI.")
    result = pd.concat(excerpts, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"{len(result)} строк, {result['value'].isna().sum()} пропусков: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/uci235_excerpt.csv"))
    parser.add_argument("--start", default="2007-04-25")
    parser.add_argument("--days", type=int, default=7, choices=range(1, 70), metavar="1..69")
    args = parser.parse_args()
    prepare(args.archive, args.output, args.start, args.days)
