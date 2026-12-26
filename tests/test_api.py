import json

import pytest
from fastapi.testclient import TestClient

from afterlight.api import app

client = TestClient(app, raise_server_exceptions=False)

HOURLY_HEADER = "date,hour,utc,demand_mw,solar_mw,wind_mw,net_mw\n"
BACKTEST_HEADER = "date,split,actual_mw,p10_mw,p50_mw,p90_mw,baseline_mw,start_hour,end_hour\n"


def _write_backtest(path, rows):
    lines = [BACKTEST_HEADER]
    for row in rows:
        lines.append(
            ",".join(
                str(value)
                for value in (
                    row["date"],
                    row["split"],
                    row["actual_mw"],
                    row["p10_mw"],
                    row["p50_mw"],
                    row["p90_mw"],
                    row["baseline_mw"],
                    row["start_hour"],
                    row["end_hour"],
                )
            )
            + "\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


@pytest.fixture
def mock_data(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    h_path = data_dir / "hourly.csv"
    b_path = data_dir / "backtest.csv"
    s_path = data_dir / "source.json"
    m_path = data_dir / "metrics.json"

    h_path.write_text(
        HOURLY_HEADER
        + "2025-01-01,17,2025-01-02T01:00:00Z,30000,1000,500,28500\n"
        + "2025-01-01,18,2025-01-02T02:00:00Z,31000,0,600,30400\n"
        + "2025-01-02,0,2025-01-02T08:00:00Z,23000,0,1200,21800\n"
        + "2025-01-02,1,2025-01-02T09:00:00Z,,,,\n"
        + "2025-01-03,0,2025-01-03T08:00:00Z,24000,-100,1000,23100\n",
        encoding="utf-8",
    )
    _write_backtest(
        b_path,
        [
            {
                "date": "2024-12-31",
                "split": "validation",
                "actual_mw": 4000.0,
                "p10_mw": 3500.0,
                "p50_mw": 4100.0,
                "p90_mw": 4500.0,
                "baseline_mw": 3900.0,
                "start_hour": 17,
                "end_hour": 20,
            },
            {
                "date": "2025-01-01",
                "split": "test",
                "actual_mw": 5000.0,
                "p10_mw": 4500.0,
                "p50_mw": 5100.0,
                "p90_mw": 5500.0,
                "baseline_mw": 4800.0,
                "start_hour": 17,
                "end_hour": 20,
            },
            {
                "date": "2025-01-02",
                "split": "test",
                "actual_mw": 6000.0,
                "p10_mw": 5800.0,
                "p50_mw": 6200.0,
                "p90_mw": 6500.0,
                "baseline_mw": 5900.0,
                "start_hour": 18,
                "end_hour": 21,
            },
        ],
    )
    s_path.write_text(json.dumps({"sources": ["EIA-930"]}), encoding="utf-8")
    m_path.write_text(json.dumps({"overall_mae": 150.5}), encoding="utf-8")

    monkeypatch.setattr("afterlight.api.HOURLY_CSV", str(h_path))
    monkeypatch.setattr("afterlight.api.BACKTEST_CSV", str(b_path))
    monkeypatch.setattr("afterlight.api.SOURCE_JSON", str(s_path))
    monkeypatch.setattr("afterlight.api.METRICS_JSON", str(m_path))
    return data_dir


def _missing_paths(tmp_path, monkeypatch):
    monkeypatch.setattr("afterlight.api.HOURLY_CSV", str(tmp_path / "hourly.csv"))
    monkeypatch.setattr("afterlight.api.BACKTEST_CSV", str(tmp_path / "backtest.csv"))
    monkeypatch.setattr("afterlight.api.SOURCE_JSON", str(tmp_path / "source.json"))
    monkeypatch.setattr("afterlight.api.METRICS_JSON", str(tmp_path / "metrics.json"))


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_evidence(mock_data):
    response = client.get("/api/v1/evidence")
    assert response.status_code == 200
    data = response.json()
    assert data == {"source": {"sources": ["EIA-930"]}, "metrics": {"overall_mae": 150.5}}


def test_days_sorted_and_schema(mock_data):
    response = client.get("/api/v1/days/2025-01-01")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"date", "hours"}
    assert data["date"] == "2025-01-01"
    assert [row["hour"] for row in data["hours"]] == [17, 18]
    assert data["hours"][0]["utc"] == "2025-01-02T01:00:00Z"
    assert set(data["hours"][0]) == {
        "date",
        "hour",
        "utc",
        "demand_mw",
        "solar_mw",
        "wind_mw",
        "net_mw",
    }


def test_days_blank_numeric_cells_become_null(mock_data):
    response = client.get("/api/v1/days/2025-01-02")
    assert response.status_code == 200
    hours = response.json()["hours"]
    assert [row["hour"] for row in hours] == [0, 1]
    assert hours[0]["net_mw"] == 21800.0
    blank = hours[1]
    for column in ("demand_mw", "solar_mw", "wind_mw", "net_mw"):
        assert blank[column] is None
        assert blank[column] != 0
    assert "null" in response.text


def test_days_negative_values_preserved(mock_data):
    response = client.get("/api/v1/days/2025-01-03")
    assert response.status_code == 200
    assert response.json()["hours"][0]["solar_mw"] == -100.0


def test_days_invalid_date_returns_422(mock_data):
    for bad in ("not-a-date", "2025-13-01", "20250101", "2025-02-30"):
        response = client.get(f"/api/v1/days/{bad}")
        assert response.status_code == 422


def test_days_missing_date_returns_404(mock_data):
    response = client.get("/api/v1/days/2025-01-09")
    assert response.status_code == 404
    assert "Traceback" not in response.text
    assert "2025-01-09" in response.json()["detail"]


def test_replay_default_2025(mock_data):
    response = client.get("/api/v1/replay")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"bounds", "rows", "summary", "capacity_mw"}
    assert data["bounds"] == {"start": "2024-12-31", "end": "2025-01-02"}
    assert [row["date"] for row in data["rows"]] == ["2025-01-01", "2025-01-02"]
    assert data["capacity_mw"] == 10000.0
    assert data["summary"]["exceedances"] == 0
    assert data["summary"]["mean_gap_mw"] == 0.0


def test_replay_capacity_and_summary(mock_data):
    response = client.get("/api/v1/replay", params={"capacity_mw": 5500})
    assert response.status_code == 200
    data = response.json()
    assert data["summary"]["n"] == 2
    assert data["summary"]["exceedances"] == 1
    assert data["summary"]["mean_gap_mw"] == 250.0
    assert data["summary"]["worst_gap_mw"] == 500.0
    assert data["summary"]["peak_mw"] == 6000.0
    assert data["summary"]["mae_mw"] == 150.0
    assert data["summary"]["baseline_mae_mw"] == 150.0
    assert data["summary"]["coverage"] == 1.0
    assert data["summary"]["p90_misses"] == 0
    rows = data["rows"]
    assert rows[0]["gap_mw"] == 0.0
    assert rows[1]["gap_mw"] == 500.0
    assert set(rows[0]) == {
        "date",
        "split",
        "actual_mw",
        "p10_mw",
        "p50_mw",
        "p90_mw",
        "baseline_mw",
        "start_hour",
        "end_hour",
        "gap_mw",
    }
    assert isinstance(rows[0]["end_hour"], int)


def test_replay_date_filter_inclusive_and_validation_bounds_full(mock_data):
    response = client.get("/api/v1/replay", params={"start": "2025-01-02", "end": "2025-01-02"})
    assert response.status_code == 200
    data = response.json()
    assert [row["date"] for row in data["rows"]] == ["2025-01-02"]
    assert data["bounds"] == {"start": "2024-12-31", "end": "2025-01-02"}
    assert data["summary"]["n"] == 1


def test_replay_empty_range_returns_400(mock_data):
    response = client.get("/api/v1/replay", params={"start": "2026-01-01"})
    assert response.status_code == 400
    response = client.get("/api/v1/replay", params={"start": "2025-02-01", "end": "2025-02-02"})
    assert response.status_code == 400


def test_replay_invalid_dates_return_422(mock_data):
    for bad in ("not-a-date", "2025-13-01", "2025-02-30", "20250101", "2025-1-1"):
        response = client.get("/api/v1/replay", params={"start": bad})
        assert response.status_code == 422, bad
        response = client.get("/api/v1/replay", params={"end": bad})
        assert response.status_code == 422, bad


def test_replay_reversed_range_returns_422(mock_data):
    response = client.get("/api/v1/replay", params={"start": "2025-01-02", "end": "2025-01-01"})
    assert response.status_code == 422


def test_replay_invalid_capacity_and_capacity_bounds(mock_data):
    for bad in ("-10", "50000.01", "abc"):
        response = client.get("/api/v1/replay", params={"capacity_mw": bad})
        assert response.status_code == 422
    for good in ("0", "50000"):
        response = client.get("/api/v1/replay", params={"capacity_mw": good})
        assert response.status_code == 200


def test_missing_files_return_503_without_leaked_paths(tmp_path, monkeypatch):
    _missing_paths(tmp_path, monkeypatch)

    for url in ("/api/v1/evidence", "/api/v1/days/2025-01-01", "/api/v1/replay"):
        response = client.get(url)
        assert response.status_code == 503, url
        detail = response.json()["detail"]
        assert "Traceback" not in detail
        assert str(tmp_path) not in detail
        assert "No such file" not in detail


def test_missing_single_evidence_file_returns_503(mock_data):
    metrics = mock_data / "metrics.json"
    metrics.unlink()
    response = client.get("/api/v1/evidence")
    assert response.status_code == 503


@pytest.mark.parametrize(
    "payload",
    ["{not json", "[]", '"text"', "null", ""],
)
def test_invalid_evidence_json_returns_503(mock_data, payload):
    (mock_data / "source.json").write_text(payload, encoding="utf-8")
    response = client.get("/api/v1/evidence")
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Expecting" not in detail
    assert "line" not in detail.lower()


def test_invalid_hourly_csv_returns_503(mock_data):
    hourly = mock_data / "hourly.csv"
    for content in (
        "",
        "date,hour\n2025-01-01,1\n",
        HOURLY_HEADER + "not-a-date,1,2025-01-02T01:00:00Z,1,2,3,4\n",
        HOURLY_HEADER + "2025-01-01,1,not-utc,1,2,3,4\n",
        HOURLY_HEADER + "2025-01-01,25,2025-01-02T01:00:00Z,1,2,3,4\n",
        HOURLY_HEADER + "2025-01-01,1,2025-01-02T01:00:00Z,1,oops,3,4\n",
    ):
        hourly.write_text(content, encoding="utf-8")
        response = client.get("/api/v1/days/2025-01-01")
        assert response.status_code == 503, content
        detail = response.json()["detail"]
        assert str(mock_data) not in detail
        assert "Traceback" not in detail


def test_invalid_backtest_csv_returns_503(mock_data):
    backtest = mock_data / "backtest.csv"
    for content in (
        "",
        "date,split\n2025-01-01,test\n",
        BACKTEST_HEADER + "bad,test,1,1,1,1,1,17,20\n",
        BACKTEST_HEADER + "2025-01-01,test,1,1,1,1,1,17,20,extra\n",
        BACKTEST_HEADER + "2025-01-01,test,x,1,1,1,1,17,20\n",
        BACKTEST_HEADER + "2025-01-01,test,1,1,1,1,1,17,99\n",
    ):
        backtest.write_text(content, encoding="utf-8")
        response = client.get("/api/v1/replay")
        assert response.status_code == 503, content
        detail = response.json()["detail"]
        assert str(mock_data) not in detail
        assert "Traceback" not in detail


def test_empty_backtest_returns_404(mock_data):
    (mock_data / "backtest.csv").write_text(BACKTEST_HEADER, encoding="utf-8")
    response = client.get("/api/v1/replay")
    assert response.status_code == 404


def test_replay_handles_blank_hourly_rows_not_needed(mock_data):
    response = client.get("/api/v1/replay", params={"start": "2025-01-01", "end": "2025-01-02"})
    assert response.status_code == 200
    assert response.json()["summary"]["n"] == 2


def test_module_relative_default_paths():
    from afterlight import api

    assert api.HOURLY_CSV.parent == api.BASE_DIR / "data"
    assert api.BACKTEST_CSV.parent == api.BASE_DIR / "data"
    assert api.SOURCE_JSON.parent == api.BASE_DIR / "data"
    assert api.METRICS_JSON.parent == api.BASE_DIR / "data"
