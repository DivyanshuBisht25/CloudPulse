from datetime import UTC, datetime

from src.cloud import collector


class FakeCW:
    def __init__(self, points):
        self.points = points

    def get_metric_statistics(self, **kwargs):
        assert kwargs["Period"] == 300 and kwargs["Statistics"] == ["Average"]
        return {"Datapoints": self.points}


class FakeS3:
    def __init__(self):
        self.calls = []

    def put_object(self, **kwargs):
        self.calls.append(kwargs)


def _pt(minute, v):
    return {"Timestamp": datetime(2026, 12, 22, 9, minute, tzinfo=UTC), "Average": v}


def test_writes_sorted_csv(monkeypatch):
    monkeypatch.setenv("INSTANCE_ID", "i-fake")
    monkeypatch.setenv("BUCKET", "b")
    s3 = FakeS3()
    out = collector.handler({}, None, cw=FakeCW([_pt(10, 5.0), _pt(5, 2.0)]), s3=s3)
    assert out == {"points": 2, "written": True}
    lines = s3.calls[0]["Body"].decode().splitlines()
    assert lines[0] == "timestamp,value"
    assert lines[1].startswith("2026-12-22 09:05:00")


def test_empty_does_not_overwrite(monkeypatch):
    monkeypatch.setenv("INSTANCE_ID", "i-fake")
    monkeypatch.setenv("BUCKET", "b")
    s3 = FakeS3()
    assert collector.handler({}, None, cw=FakeCW([]), s3=s3)["written"] is False
    assert s3.calls == []
