"""Official injury report parser, on a real report (Dec 15, 2026, 12:45 PM ET, 3 pages)."""

from pathlib import Path

import pandas as pd
import pytest

from nba_model import injuries

PDF = Path(__file__).parent / "fixtures" / "Injury-Report_2026-12-15_12_45PM.pdf"


@pytest.fixture(scope="module")
def report():
    return injuries.parse_report(PDF.read_bytes())


def test_all_pages_and_teams(report):
    assert report.matchup.nunique() == 15 and report.team.nunique() == 28
    listed = report[report.status.notna()]
    assert listed.status.value_counts().to_dict() == {"Out": 15, "Questionable": 3, "Doubtful": 1}
    assert (report[report.status.isna()].reason == "NOT YET SUBMITTED").all()


def test_rows_carry_their_group_and_names_are_first_last(report):
    r = report.set_index("player_name_raw")
    assert r.loc["Damian Lillard", ["matchup", "team", "status"]].tolist() == ["DEN@POR", "Portland Trail Blazers", "Doubtful"]
    assert r.loc["Ernest Udeh Jr.", "team"] == "Cleveland Cavaliers"
    assert r.loc["De'Aaron Fox", "game_date"] == pd.Timestamp("2026-12-15").date()


def test_wrapped_reason_goes_to_its_own_player(report):
    r = report.set_index("player_name_raw").reason
    assert r["Nae'Qwan Tomlin"] == "Injury/Illness - Low Back Stress Reaction"
    assert r["Evan Mobley"] == "Injury/Illness - Illness"


def test_report_time_and_ruled_out():
    url = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-15_12_45PM.pdf"
    assert injuries.report_time(url) == pd.Timestamp("2026-12-15 12:45", tz="America/New_York")
    m = pd.DataFrame({"status": ["Out", "Doubtful", "Questionable", "Out"], "team_id": [1, 1, 1, 2],
                      "player_id": [10, 11, 12, None]})
    assert injuries.ruled_out(m) == {(1, 10), (1, 11)}
