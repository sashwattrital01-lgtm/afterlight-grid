"""Unit tests for afterlight.ingest (offline, fixture-based)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Self
from unittest.mock import patch

import pandas as pd
import pytest

from afterlight import ingest

LEGACY_HEADER = [
    "Balancing Authority",
    "Data Date",
    "Hour Number",
    "Local Time at End of Hour",
    "UTC Time at End of Hour",
    "Demand (MW)",
    "Demand (MW) (Imputed)",
    "Demand (MW) (Adjusted)",
    "Net Generation (MW) from Solar",
    "Net Generation (MW) from Solar (Imputed)",
    "Net Generation (MW) from Solar (Adjusted)",
    "Net Generation (MW) from Wind",
    "Net Generation (MW) from Wind (Imputed)",
    "Net Generation (MW) from Wind (Adjusted)",
]

SPLIT_HEADER = [
    "Balancing Authority",
    "Data Date",
    "Hour Number",
    "Local Time at End of Hour",
    "UTC Time at End of Hour",
    "Demand (MW)",
    "Demand (MW) (Imputed)",
    "Demand (MW) (Adjusted)",
    "Net Generation (MW) from Solar without Integrated Battery Storage",
    "Net Generation (MW) from Solar with Integrated Battery Storage",
    "Net Generation (MW) from Solar without Integrated Battery Storage (Imputed)",
    "Net Generation (MW) from Solar without Integrated Battery Storage (Adjusted)",
    "Net Generation (MW) from Solar witho Integrated Battery Storage (Adjusted)",
    "Net Generation (MW) from Wind without Integrated Battery Storage",
    "Net Generation (MW) from Wind with Integrated Battery Storage",
    "Net Generation (MW) from Wind without Integrated Battery Storage (Imputed)",
    "Net Generation (MW) from Wind without Integrated Battery Storage (Adjusted)",
    "Net Generation (MW) from Pumped Storage  (Adjusted)",
]


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_detect_schema_legacy_and_split() -> None:
    legacy = ingest.detect_schema(LEGACY_HEADER)
    assert legacy["schema_name"] == "legacy_2021_2024h1"
    assert legacy["solar_cols"] == ["Net Generation (MW) from Solar"]

    split = ingest.detect_schema(SPLIT_HEADER)
    assert split["schema_name"] == "battery_split_2024h2_2025"
    assert len(split["solar_cols"]) == 2
    assert len(split["wind_cols"]) == 2

    with pytest.raises(ValueError, match="Missing required identity"):
        ingest.detect_schema(["Balancing Authority"])

    with pytest.raises(ValueError, match="Unrecognized EIA-930"):
        ingest.detect_schema(["Balancing Authority", "UTC Time at End of Hour", "Demand (MW)"])


def test_parse_legacy_preserves_raw_and_filters_ciso(tmp_path: Path) -> None:
    p = _write_csv(
        tmp_path / "EIA930_BALANCE_2021_Jan_Jun.csv",
        LEGACY_HEADER,
        [
            # Non-CISO row must be excluded
            [
                "PJM",
                "01/07/2021",
                "15",
                "01/07/2021 3:00:00 PM",
                "01/07/2021 8:00:00 PM",
                "99999",
                "",
                "99999",
                "100",
                "",
                "100",
                "200",
                "",
                "200",
            ],
            # Negative wind preserved; adjusted/imputed must NOT overwrite raw
            [
                "CISO",
                "01/07/2021",
                "15",
                "01/07/2021 3:00:00 PM",
                "01/07/2021 11:00:00 PM",
                "25000",
                "",
                "25000",
                "3000",
                "",
                "3000",
                "-22",
                "98",
                "98",
            ],
            # Missing raw row stays NaN even though Imputed/Adjusted are populated
            [
                "CISO",
                "01/07/2021",
                "16",
                "01/07/2021 4:00:00 PM",
                "01/08/2021 12:00:00 AM",
                "",
                "26000",
                "26000",
                "",
                "1500",
                "1500",
                "",
                "400",
                "400",
            ],
        ],
    )
    df, meta = ingest.parse_balance_file(p, url="https://example.test/legacy.csv", cache_hit=True)
    assert len(df) == 2
    assert meta["schema_name"] == "legacy_2021_2024h1"
    assert meta["raw_vs_adjusted"]["wind"]["raw_differs_from_adjusted"] == 1
    assert meta["missing_demand_rows"] == 1

    first = df.iloc[0]
    assert first["date"] == "2021-01-07"
    assert first["hour"] == 15
    assert first["utc"] == "2021-01-07T23:00:00Z"
    assert first["wind_mw"] == -22.0
    assert first["net_mw"] == 25000.0 - 3000.0 - (-22.0)

    second = df.iloc[1]
    assert pd.isna(second["demand_mw"])
    assert pd.isna(second["solar_mw"])
    assert pd.isna(second["wind_mw"])
    assert pd.isna(second["net_mw"])


def test_parse_split_schema_combines_battery_columns_and_preserves_nan(tmp_path: Path) -> None:
    p = _write_csv(
        tmp_path / "EIA930_BALANCE_2025_Jan_Jun.csv",
        SPLIT_HEADER,
        [
            # Both without and with present
            [
                "CISO",
                "02/01/2025",
                "12",
                "02/01/2025 12:00:00 PM",
                "02/01/2025 8:00:00 PM",
                "24000",
                "",
                "24000",
                "10000",
                "250",
                "",
                "10000",
                "",
                "1500",
                "50",
                "",
                "1500",
                "",
            ],
            # Only without present (with blank, as in real CISO)
            [
                "CISO",
                "02/01/2025",
                "13",
                "02/01/2025 1:00:00 PM",
                "02/01/2025 9:00:00 PM",
                "23500",
                "",
                "23500",
                "9500",
                "",
                "",
                "9500",
                "",
                "1600",
                "",
                "",
                "1600",
                "",
            ],
            # Both missing -> must stay NaN (not 0)
            [
                "CISO",
                "02/01/2025",
                "14",
                "02/01/2025 2:00:00 PM",
                "02/01/2025 10:00:00 PM",
                "23000",
                "",
                "23000",
                "",
                "",
                "8000",
                "8000",
                "",
                "",
                "",
                "1400",
                "1400",
                "",
            ],
        ],
    )
    df, meta = ingest.parse_balance_file(p)
    assert meta["schema_name"] == "battery_split_2024h2_2025"
    assert len(meta["header_anomalies"]) == 2
    assert df.iloc[0]["solar_mw"] == 10250.0
    assert df.iloc[0]["wind_mw"] == 1550.0
    assert df.iloc[0]["net_mw"] == 24000.0 - 10250.0 - 1550.0
    assert df.iloc[1]["solar_mw"] == 9500.0
    assert df.iloc[1]["wind_mw"] == 1600.0
    assert pd.isna(df.iloc[2]["solar_mw"])
    assert pd.isna(df.iloc[2]["wind_mw"])
    assert pd.isna(df.iloc[2]["net_mw"])


def test_dst_transitions_from_utc(tmp_path: Path) -> None:
    # Spring forward: 2024-03-10 (23 hours, hour 2 absent)
    spring_utcs = pd.date_range("2024-03-10 08:00", "2024-03-11 06:00", freq="h", tz="UTC")
    # Fall back: 2024-11-03 (25 hours, hour 1 appears twice)
    fall_utcs = pd.date_range("2024-11-03 07:00", "2024-11-04 07:00", freq="h", tz="UTC")
    # Boundary hour belonging to Pacific 2026-01-01 hour 0
    boundary = pd.DatetimeIndex(["2026-01-01 08:00"], tz="UTC")

    rows = []
    for ts in list(spring_utcs) + list(fall_utcs) + list(boundary):
        pac = ts.tz_convert("America/Los_Angeles")
        rows.append(
            [
                "CISO",
                pac.strftime("%m/%d/%Y"),
                str(pac.hour),
                pac.strftime("%m/%d/%Y %I:%M:%S %p"),
                ts.strftime("%m/%d/%Y %I:%M:%S %p"),
                "20000",
                "",
                "20000",
                "1000",
                "",
                "1000",
                "500",
                "",
                "500",
            ]
        )

    csv_path = _write_csv(tmp_path / "dst.csv", LEGACY_HEADER, rows)
    df, meta = ingest.build_hourly_dataset([{"path": csv_path, "url": "local", "cache_hit": True}])

    spring_df = df[df["date"] == "2024-03-10"]
    assert len(spring_df) == 23
    assert 2 not in spring_df["hour"].tolist()

    fall_df = df[df["date"] == "2024-11-03"]
    assert len(fall_df) == 25
    assert fall_df["hour"].tolist().count(1) == 2
    assert fall_df["utc"].nunique() == 25

    assert "2026-01-01" not in df["date"].values
    assert meta["exclusions"][0]["rows"] == 1
    assert meta["data_quality"]["non_24_hour_pacific_dates"] == {
        "2024-03-10": 23,
        "2024-11-03": 25,
    }


def test_duplicate_handling_and_write_outputs(tmp_path: Path) -> None:
    row_a = [
        "CISO",
        "06/30/2024",
        "23",
        "06/30/2024 11:00:00 PM",
        "07/01/2024 6:00:00 AM",
        "25000",
        "",
        "25000",
        "0",
        "",
        "0",
        "1000",
        "",
        "1000",
    ]
    row_b = [
        "CISO",
        "06/30/2024",
        "23",
        "06/30/2024 11:00:00 PM",
        "07/01/2024 6:00:00 AM",
        "26000",
        "",
        "26000",
        "0",
        "",
        "0",
        "1000",
        "",
        "1000",
    ]
    f1 = _write_csv(tmp_path / "f1.csv", LEGACY_HEADER, [row_a])
    f2 = _write_csv(tmp_path / "f2.csv", LEGACY_HEADER, [row_a])
    f_conflict = _write_csv(tmp_path / "fc.csv", LEGACY_HEADER, [row_b])

    df, meta = ingest.build_hourly_dataset([{"path": f1}, {"path": f2}])
    assert len(df) == 1
    assert meta["exclusions"][0]["reason"] == "exact_duplicate_utc_across_files"

    with pytest.raises(ValueError, match="Conflicting duplicate"):
        ingest.build_hourly_dataset([{"path": f1}, {"path": f_conflict}])

    out_csv = tmp_path / "hourly.csv"
    out_json = tmp_path / "source.json"
    df_with_nan = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "date": "2024-06-30",
                        "hour": 23,
                        "utc": "2024-07-01T07:00:00Z",
                        "demand_mw": float("nan"),
                        "solar_mw": float("nan"),
                        "wind_mw": float("nan"),
                        "net_mw": float("nan"),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    ingest.write_outputs(df_with_nan, meta, out_csv=out_csv, out_json=out_json)

    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "date,hour,utc,demand_mw,solar_mw,wind_mw,net_mw"
    assert lines[1] == "2024-06-30,23,2024-07-01T06:00:00Z,25000,0,1000,24000"
    assert lines[2] == "2024-06-30,23,2024-07-01T07:00:00Z,,,,"
    parsed_meta = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_meta["balancing_authority"] == "CISO"


def test_download_retry_and_offline_cache(tmp_path: Path) -> None:
    payload = (
        ",".join(LEGACY_HEADER) + "\nCISO,01/01/2021,1,01/01/2021 1:00:00 AM,01/01/2021 9:00:00 AM,"
        "21000,,21000,-40,,-40,1200,,1200\n"
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        status = 200

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    attempts = {"count": 0}

    def _fake_urlopen(req: object, timeout: int = 120) -> _FakeResp:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise OSError("transient network error")
        return _FakeResp(payload)

    dest = tmp_path / "raw" / "EIA930_BALANCE_2021_Jan_Jun.csv"
    with (
        patch("afterlight.ingest.urllib.request.urlopen", side_effect=_fake_urlopen),
        patch("afterlight.ingest.time.sleep"),
    ):
        ingest.download_file("https://example.test/file.csv", dest, retries=2, backoff_seconds=0.0)

    assert dest.exists()
    assert not dest.with_suffix(".csv.part").exists()
    assert attempts["count"] == 2

    # Second call uses cache without hitting network
    entries = [
        {
            "filename": dest.name,
            "url": "https://example.test/file.csv",
            "year": 2021,
            "half": "Jan_Jun",
        }
    ]
    resolved = ingest.ensure_raw_files(tmp_path / "raw", entries, offline=True)
    assert resolved[0]["cache_hit"] is True

    # Offline fails clearly when file is missing
    missing_entries = [
        {
            "filename": "missing.csv",
            "url": "https://example.test/m.csv",
            "year": 2021,
            "half": "Jul_Dec",
        }
    ]
    with pytest.raises(FileNotFoundError, match="Offline mode"):
        ingest.ensure_raw_files(tmp_path / "raw", missing_entries, offline=True)
