"""History in Supabase: a JSON round trip gives back the same frames, and upload order and filters."""

import json

import pandas as pd
import pytest

from nba_model import db, store
from tests.test_db import FakeSession

LOCAL = store.IN_DIR


@pytest.mark.skipif(not (LOCAL / "games.parquet").exists(), reason="local history not built")
@pytest.mark.parametrize("name", list(store.TABLES))
def test_json_round_trip_keeps_types(name):
    df = store.local_table(name).head(300).reset_index(drop=True)
    back = store.typed(name, pd.DataFrame(json.loads(json.dumps(db.records(df)))))[df.columns]

    def norm(x: pd.DataFrame) -> pd.DataFrame:     # one spelling for "missing", numbers as floats
        out = {}
        for c in x.columns:
            col = x[c]
            if col.isna().all():
                out[c] = pd.Series(["None"] * len(col))
            elif col.dtype.kind in "fiu" or str(col.dtype) == "Int64":
                out[c] = pd.to_numeric(col).astype(float)
            else:
                out[c] = col.astype(object).where(col.notna(), None).astype(str)
        return pd.DataFrame(out)

    pd.testing.assert_frame_equal(norm(back), norm(df), check_exact=False, rtol=1e-9)
    for c in df.columns:      # columns with data keep their kind (int, float, bool, object, datetime)
        if df[c].notna().any():
            assert back[c].dtype.kind == df[c].dtype.kind, (name, c, back[c].dtype, df[c].dtype)


def test_upload_order_and_since_filter():
    s = FakeSession()
    sb = db.Supabase("https://x", "k", session=s)
    games = pd.DataFrame({"game_id": ["0022600001", "0022600002"], "game_date": ["2026-12-14", "2026-12-15"]})
    box = pd.DataFrame({"game_id": ["0022600001", "0022600002"], "player_id": [1, 2]})
    teams = pd.DataFrame({"team_id": [1]})
    sent = store.upload(sb, {"player_game_stats": box, "games": games, "teams": teams}, since="2026-12-15")
    assert [c["url"].rsplit("/", 1)[1] for c in s.calls] == ["teams", "games", "player_game_stats"]
    assert sent == {"teams": 1, "games": 1, "player_game_stats": 1}
    assert s.calls[2]["params"] == {"on_conflict": "game_id,player_id"}


def test_season_prefixes():
    assert store.season_prefixes("2025-26") == ["00225", "00425", "00525"]
