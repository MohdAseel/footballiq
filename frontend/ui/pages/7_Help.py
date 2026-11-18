"""Help: short user guide for non-technical users."""

from __future__ import annotations

import streamlit as st

from ui.components import footer, setup_page

GUIDE = """
### What FootballIQ does
FootballIQ looks at what a player does on the pitch — shooting, passing, dribbling, defending
and where on the pitch that happens — and tells you which **tactical role** those statistics
fit best.

### Roles
| Code | Role | In short |
|---|---|---|
| CB | Centre-Back | Central defender |
| FB | Full-Back | Wide defender who also attacks |
| DM | Defensive Midfielder | Protects the defence |
| CM | Central Midfielder | Links defence and attack |
| AM | Attacking Midfielder | Creates chances |
| W | Winger | Attacks down the flanks |
| CF | Centre-Forward | Main goal scorer |

### How to use it
1. **Role Finder → Existing player:** type part of a name or team, press Enter and click the
   player in the list; the role is predicted at once, with the time the answer took.
2. **Role Finder → Enter statistics:** choose a starting template (for example *Typical
   Winger*) to see its role at once, then change the numbers you know and press *Find the
   role*. Every box shows its allowed range; values outside it cannot be entered.
3. **Player Profile:** radar chart and table showing how the player ranks (percentiles), a
   pitch heat map of where the player touches the ball, and how the role changed across
   seasons.
4. **Similar Players:** players with the closest statistical profile, optionally limited to a
   competition, season or type of data; compare two players.
5. **Compare Players:** any two player-seasons side by side, with the statistics where they
   differ most.
6. **Out of Position:** players whose statistics fit a different role from the one they were
   listed in.
7. **Role Explorer:** the typical numbers of each role and what makes it different.
8. **Pipeline Console:** for administrators — data pipeline status, errors, model versions,
   rollback, input drift, retraining (automatic after drift alerts, or started by hand) and
   live Grafana dashboards (tab *Live dashboards*), plus links to MLflow and Grafana. The
   *Models* tab also shows each version's model card (data, results, limitations).

### Reading the results
- **Confidence** is the model's probability for the top role. Below 50% means the player is
  a hybrid; look at *Could also play as*.
- **Why this role?** Green bars are statistics that point towards the role, red bars point away.
- All numbers are **per 90 minutes** unless they are percentages (0–1) or pitch positions.
  Pitch depth runs from 0 (own goal) to 120 (opponent goal); width from 0 (centre) to 40 (wing).

### If something goes wrong
- *"The FootballIQ service is not reachable"*: the backend is starting or stopped; wait a
  minute and refresh the page.
- *"The model is not loaded yet"*: no model has been trained/deployed; ask the administrator
  to run the pipeline.
- Red messages under a form list the boxes that need a different value.
"""


def sections(guide: str) -> list[tuple[str, str]]:
    """Split the guide at its ``###`` headings into (title, body) pairs."""
    parts = [p.strip() for p in guide.split("### ") if p.strip()]
    return [(p.split("\n", 1)[0].strip(), p.split("\n", 1)[1] if "\n" in p else "")
            for p in parts]


def main() -> None:
    """Render the help page: one tab per guide section, so nothing needs long scrolling."""
    setup_page("Help", "help")
    guide = sections(GUIDE)
    for (_, body), tab in zip(guide, st.tabs([title for title, _ in guide]), strict=True):
        tab.markdown(body)
    footer()


main()
