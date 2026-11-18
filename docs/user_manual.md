# FootballIQ — User Manual

FootballIQ tells you which tactical role a footballer really plays, based on what they do in
matches: their passes, shots, tackles, where they touch the ball and more. It shows how sure it
is, which other roles the player could fill, and why it decided.

You do not need to know anything about machine learning to use it.

## 1. Opening FootballIQ

Open <http://localhost:8501> in a web browser (Chrome, Firefox or Edge) on the computer where
FootballIQ is running. The first time, a short kick-off animation plays while the app loads.

The menu on the left lists every page. Click a name to open that page. The footballer doing
keepy-uppies at the bottom of the menu is a small game: tap the ball (or click the footballer area
and press Space) and keep it in the air with more taps. Tapping the side of the ball sends it the
other way. The game only runs in the browser and never affects results; the best score is kept on
this computer.

| Page | Use it to |
|---|---|
| Home (Role Finder) | Find the role of a player, or of statistics you type in |
| Player Profile | See one player's strengths, touch map and role over the seasons |
| Similar Players | Find players whose statistics look most alike |
| Compare Players | Put two players side by side |
| Out of Position | Find players whose statistics fit a different role from the one they played |
| Role Explorer | See what a typical player in each role does |
| Pipeline Console | Check the system behind the app (for technical staff) |
| Help | Read a short guide inside the app, one tab per topic |

## 2. Find a player's role

![Role Finder with a result](images/role_finder.png)

1. On **Home**, stay on the **Existing player** tab.
2. Type at least two letters of a player's name or team in **Search a player by name or team**,
   for example `Kante` or `Barcelona`, and press Enter. Accents are optional.
3. Every matching player-season appears in a list next to the search box, newest season first.
   Each row shows the team, the competition, the season and the position the player mostly
   played. Click a row to choose it; nothing is chosen until you click (a single match is chosen
   for you). The same list appears on Player Profile, Similar Players and Compare Players.
4. Clicking a row runs the model straight away; there is no extra button. The page scrolls down
   to the result, and the note above it shows how long the answer took (for example
   "Answered in 60 ms": the request, the model and the reply together).

### Reading the result

- **The card** on the left shows the player's name, team and season, the predicted role (on the
  round badge and written out), and how strongly the statistics match it, for example
  "87% match".
- The top of the card plays a short football move for the predicted role, for example a sliding
  tackle for a centre-back, a long-range shot for a central midfielder or a bicycle kick for a
  centre-forward. It is decoration only and stops if your device is set to reduce motion.
- The four lines on the card are the statistics that weighed most, each with the value for a
  typical player in that role. A green bar supports the role; a red bar argues against it.
- **Could also play** lists other roles that fit, with their percentages.
- **The pitch** on the right shows every role at its usual position. Bigger dots mean more
  likely roles, and the number under each dot is that role's chance ("<1%" when it is tiny). The players run to their positions and the ball is passed to the predicted role,
  which gets a gold ring.
- If the player actually spent most minutes in a different role, a note says so. This is not an
  error: it means the player's statistics look like another role, which is often interesting
  for scouting.
- **Why this role?** (under the pitch) lists more statistics. Bars to the right point towards the predicted role,
  bars to the left away from it; longer bars matter more. Hover over a bar for details.
- **Chance of each role** (under the card) shows all seven roles.

## 3. Find the role of statistics you type in

![Entering statistics by hand](images/role_finder_manual.png)

1. On **Home**, open the **Enter statistics** tab.
2. In **Start from**, pick **Average player** or a typical role (you can also type its name and
   press Enter). The form fills with sensible values, the role is predicted straight away and
   the page scrolls down to the result.
3. To describe your own player, open **Statistics used (open to adjust them)**, pick a group tab
   (Attacking, Passing, Defending and so on) and change the numbers you know. Most values are
   **per 90 minutes**: for example 2.5 tackles per 90 means 2.5 tackles in an average full match.
   Hover over the **?** next to a field to see what it means and its usual range.
4. Optionally type a name, then click **Find the role** at the top of the form. The statistics
   fold away and the page scrolls to the new result. Your numbers are kept for the next try.

Every result starts with a sentence saying what the model used: the statistics entered, or for an
existing player that player's season statistics. The position a player was listed in is never
an input; it is shown only for comparison.

The form only accepts values in a sensible range. If a value is missing or out of range, a
message names the field and the allowed range; correct it and click again.

## 4. Player Profile

![Player Profile](images/player_profile.png)

Search for a player as in section 2. The page shows:

- **The fact strip**: the role played most, minutes, matches and main position.
- **The radar**: how the player ranks on twelve key statistics. 90% means better than 90% of
  players. Switch **Compare percentiles against** to *Same-role players* to compare only with
  players in the same role.
- **Minutes by role**: how long the player spent in each role.
- **Where the player touches the ball**: a pitch split into zones, with the share of touches in
  each. The team attacks to the right.
- **Role across seasons**: one bar per season, coloured by how strongly that season's statistics
  point to each role. It appears only when the player has more than one season in the data.
- **Full statistics**: one tab per group (attacking, passing, defending and so on); each lists
  every statistic with the value, the typical value for the role, the percentile and a plain
  explanation.

## 5. Similar Players and Compare Players

![Similar Players](images/similar_players.png)

**Similar Players** lists the players whose statistics are closest to the one you pick.

- Use **How many players to show** to change the list length.
- Turn on **Only the same role** to keep players of the same role.
- Open **Filter the similar players** to limit the list to a type of data (full league seasons,
  single-club seasons, international tournaments), a competition or a season.
- In **Compare side by side**, pick one of them to overlay both radars.

![Compare Players](images/compare_players.png)

**Compare Players** puts any two player-seasons side by side: a combined radar, how the model
sees each of them, an overall similarity score and the statistics where they differ most.

## 6. Out of Position and Role Explorer

**Out of Position** lists players whose statistics clearly point to a different role from the one
they played most. Use the filters for competition and minimum confidence.

![Role Explorer](images/role_explorer.png)

**Role Explorer**: pick a role to see what makes it different from other roles and the typical
range of each statistic (low, typical and high).

## 7. Pipeline Console (technical staff)

![Pipeline Console](images/pipeline_console.png)

This page shows the system that trains and serves the model:

- **Overview**: every pipeline step, coloured green (last run succeeded), red (failed) or grey
  (not run), with timings and processing speed.
- **Runs & errors**: every run, with failures and their error messages.
- **Models**: the model versions and which one is in use. **Roll back** switches to an earlier
  version.
- **Drift & retraining**: whether the players being looked up differ from the training data,
  and the status of automatic retraining. A retraining run can also be started here.
- **Live dashboards**: charts of traffic, speed, errors and model behaviour.

## 8. Messages and what to do

| Message | What it means | What to do |
|---|---|---|
| "Search for a player to kick off" | No search yet | Type at least two letters of a name or team |
| "No player found" | Nothing matches the search | Check the spelling, or search by team |
| "Some inputs are missing or out of range" | A typed value is not allowed | Correct the field named in the message |
| "The prediction service is not available" | The model is restarting or switching versions | Wait a few seconds and try again |
| "The backend cannot be reached" | The server behind the app is not running | Ask the person who runs FootballIQ to start it |

## 9. Words used in FootballIQ

| Term | Meaning |
|---|---|
| Role | What a player does on the pitch: CB centre-back, FB full-back, DM defensive midfielder, CM central midfielder, AM attacking midfielder, W winger, CF centre-forward |
| Match (percentage) | How strongly the statistics fit the predicted role |
| Per 90 | A count scaled to one full 90-minute match |
| Percentile | 90% means the player is above 90% of the comparison group |
| xG (expected goals) | How likely the player's shots were to become goals, based on where and how they were taken |
| xT (expected threat) | How much a pass or carry moved the ball into more dangerous areas |
| Player-season | One player in one competition and season, for example Kanté, Premier League 2015/2016 |

## 10. Good to know

- Predictions are estimates from statistics, not scouting verdicts. Players with few minutes are
  not included (at least 450 minutes in leagues, 270 in tournaments).
- Attacking midfielders are the hardest role to tell apart from central midfielders, wingers
  and strikers. Some wingers, central midfielders and strikers are shown as attacking
  midfielders too. When the result is AM with a low match percentage, check **Could also play**:
  the player's real role is often the second suggestion.
- Data: StatsBomb Open Data, men's competitions since 2003.
