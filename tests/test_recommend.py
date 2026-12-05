from src.models.recommend import recommend


def test_edges():
    assert recommend(19, 19).startswith("LOW")
    assert recommend(20, 20).startswith("NORMAL")
    assert recommend(69, 69).startswith("NORMAL")
    assert recommend(70, 10).startswith("HIGH")
