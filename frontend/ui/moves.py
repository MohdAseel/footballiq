"""Signature-move animations for the role card: a short football scene per predicted role.

Each scene is an inline SVG of jointed stick players (hip, knees, shoulders) animated with CSS
keyframes. The keyframes are generated here from a small timeline per move, so a move is
described in football terms (where the body is, how far each leg swings) instead of hand-written
CSS. Nothing runs in the browser besides CSS, and visitors who ask for reduced motion see a still
scene.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DURATION = 6.0          # seconds per loop; every part of a scene shares it
VIEW_W, VIEW_H = 324, 100   # about 3:1, the shape of the card header
GROUND = 92             # y of the grass line; boots rest on it
HIP = GROUND - 34       # hip height of a standing player
BALL_R = 4.6
INK = "#1B1F3B"
SKIN = ("#B07B52", "#8A5A3B")
GOAL_X = 286            # near post of the goal (scenes with a goal)

BALL = (f'<g class="mv-ball"><g class="mv-spin"><circle r="{BALL_R}" fill="#FFFFFF" '
        f'stroke="{INK}" stroke-width="1"/><path d="M0 -1.9 L1.8 -0.6 L1.1 1.5 L-1.1 1.5 '
        f'L-1.8 -0.6 Z" fill="{INK}"/></g></g>')


@dataclass
class Player:
    """One player in a scene: start position, facing and kit."""

    x: float
    mirror: bool          # True when the player faces left
    shirt: str
    shorts: str
    socks: str
    skin: str
    boot: str


@dataclass
class Scene:
    """A move as keyframe tracks: body (x, y, rotation, facing) and limb angles over 0-100 %."""

    name: str
    players: dict[str, Player] = field(default_factory=dict)
    tracks: dict[tuple[str, str], dict[float, tuple[float, ...]]] = field(default_factory=dict)
    goal: bool = False
    flip: bool = False    # mirror the whole scene (keeps the action clear of the badge)

    def body(self, who: str, pct: float, x: float, y: float = HIP, rot: float = 0,
             face: float = 1) -> None:
        """Place a player's hip at (x, y) in scene units; rot > 0 leans forward.

        ``face=-1`` turns the player round; the lean is then mirrored too (rot > 0 leans back).
        """
        self.tracks.setdefault((who, "b"), {})[pct] = (x, y, rot, face)

    def pose(self, who: str, pct: float, **angles: float) -> None:
        """Set limb angles in degrees; negative swings a leg or arm forward."""
        for part, angle in angles.items():
            self.tracks.setdefault((who, part), {})[pct] = (angle,)

    def stand(self, who: str, pct: float) -> None:
        """Neutral standing pose."""
        self.pose(who, pct, tf=0, sf=0, tb=0, sb=0, af=8, ab=-8)

    def run(self, who: str, start: float, end: float, step: float = 3.0) -> None:
        """Running stride between two times: legs and arms alternate every ``step`` %."""
        stride = ({"tf": -38, "sf": 25, "tb": 28, "sb": 75, "af": 40, "ab": -40},
                  {"tf": 28, "sf": 75, "tb": -38, "sb": 25, "af": -40, "ab": 40})
        pct, k = start, 0
        while pct <= end:
            self.pose(who, pct, **stride[k % 2])
            pct, k = round(pct + step, 2), k + 1

    def ball(self, pct: float, x: float, y: float = GROUND - BALL_R) -> None:
        """Ball centre at (x, y)."""
        self.tracks.setdefault(("ball", "ball"), {})[pct] = (x, y)

    def net(self, pct: float, shift: float) -> None:
        """Net bulge to the right by ``shift`` units."""
        self.tracks.setdefault(("net", "net"), {})[pct] = (shift,)

    # Rendering ------------------------------------------------------------------------------

    def _transform(self, who: str, part: str, value: tuple[float, ...]) -> str:
        if part == "b":
            p = self.players[who]
            x, y, rot, face = value
            dx = (x - p.x) * (-1 if p.mirror else 1)
            return (f"translate({dx:.1f}px,{y - HIP:.1f}px) rotate({rot:.0f}deg) "
                    f"scale({face:g},1)")
        if part == "ball":
            return f"translate({value[0]:.1f}px,{value[1]:.1f}px)"
        if part == "net":
            return f"translate({value[0]:.1f}px,0)"
        return f"rotate({value[0]:.0f}deg)"

    def css(self) -> str:
        """Keyframes and the rules that attach them to this scene's elements."""
        rules = []
        for (who, part), frames in self.tracks.items():
            keys = sorted(frames)
            frames = {0.0: frames[keys[0]], **frames, 100.0: frames[keys[-1]]}
            name = f"mv-{self.name}-{who}-{part}"
            steps = " ".join(f"{pct:g}% {{ transform: {self._transform(who, part, value)}; }}"
                             for pct, value in sorted(frames.items()))
            rules.append(f"@keyframes {name} {{ {steps} }}")
            easing = "linear" if part in ("ball", "b") else "ease-in-out"
            if part == "b":
                selector = f".mv-{self.name} .mv-{who}.mv-b"
            elif part in ("ball", "net"):
                selector = f".mv-{self.name} .mv-{part}"
            else:
                selector = f".mv-{self.name} .mv-{who} .mv-{part}"
            rules.append(f"{selector} {{ animation: {name} {DURATION}s {easing} infinite; }}")
        return "\n".join(rules)

    def _player_svg(self, who: str) -> str:
        p = self.players[who]

        def leg(side: str) -> str:
            return (f'<g class="mv-t{side}"><line y2="17" stroke="{p.skin}" stroke-width="5.5"/>'
                    f'<g transform="translate(0 17)"><g class="mv-s{side}">'
                    f'<line y2="13.5" stroke="{p.socks}" stroke-width="5"/>'
                    f'<rect x="-3" y="12.6" width="9" height="4.4" rx="2.2" fill="{p.boot}"/>'
                    f'</g></g></g>')

        def arm(side: str) -> str:
            return (f'<g transform="translate(0 -21)"><g class="mv-a{side}">'
                    f'<line y2="17" stroke="{p.skin}" stroke-width="4.2"/>'
                    f'<line y2="6" stroke="{p.shirt}" stroke-width="6.4"/></g></g>')

        body = (arm("b") + leg("b")
                + f'<line y1="1" y2="-21" stroke="{p.shirt}" stroke-width="10.5"/>'
                + f'<path d="M-5.6 -3 H5.6 L7 7 H-7 Z" fill="{p.shorts}"/>'
                + f'<circle cx="0.8" cy="-30" r="6.4" fill="{p.skin}"/>'
                + f'<path d="M-5.7 -30.5 Q-5.2 -37.6 1.4 -37.2 Q6.8 -36.8 7 -32.2 Q2 -33.8 '
                  f'-1.2 -32.8 L-3.4 -27.6 Z" fill="{INK}"/>'
                + leg("f") + arm("f"))
        flip = " scale(-1 1)" if p.mirror else ""
        return (f'<g transform="translate({p.x} {HIP}){flip}">'
                f'<g class="mv-{who} mv-b" stroke-linecap="round">{body}</g></g>')

    def svg(self, tint: str) -> str:
        """The scene: tinted sky, grass strip, goal (when used), players and ball."""
        goal = ""
        if self.goal:
            net = "".join(f'<line x1="{GOAL_X + i * 4.4:.1f}" y1="{50 + i * 1.4:.1f}" '
                          f'x2="{GOAL_X + i * 4.4:.1f}" y2="{GROUND}"/>' for i in range(1, 6))
            net += "".join(f'<line x1="{GOAL_X}" y1="{y}" x2="{GOAL_X + 24}" y2="{y + 4}"/>'
                           for y in (58, 70, 82))
            goal = ('<g stroke="#FFFFFF" stroke-linecap="round" fill="none">'
                    f'<g class="mv-net" stroke-opacity="0.75" stroke-width="0.8">{net}</g>'
                    f'<path d="M{GOAL_X} {GROUND} V48 H{GOAL_X + 24} L{GOAL_X + 26} {GROUND}" '
                    'stroke-width="2.6"/></g>')
        players = "".join(self._player_svg(who) for who in self.players)
        flip = f' transform="translate({VIEW_W} 0) scale(-1 1)"' if self.flip else ""
        mowing = "".join(f'<rect x="{x}" y="{GROUND}" width="45" height="{VIEW_H - GROUND}" '
                         f'fill="#FFFFFF" fill-opacity="0.08"/>' for x in range(0, VIEW_W, 90))
        return (f'<svg class="mv-scene mv-{self.name}" viewBox="0 0 {VIEW_W} {VIEW_H}" '
                f'aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg">'
                f'<rect width="{VIEW_W}" height="{VIEW_H}" fill="{tint}"/>'
                f'<rect y="{GROUND}" width="{VIEW_W}" height="{VIEW_H - GROUND}" fill="#2F7D4A"/>'
                f'{mowing}<g class="mv-stage"><g{flip}>{goal}{players}{BALL}</g></g></svg>')


def _hero(x: float, mirror: bool, color: str) -> Player:
    """The predicted role's player, in the role's kit."""
    return Player(x, mirror, shirt=color, shorts="#FFFFFF", socks=color, skin=SKIN[0], boot=INK)


def _opponent(x: float, mirror: bool) -> Player:
    """The other team: dark kit, white boots."""
    return Player(x, mirror, shirt=INK, shorts="#3A4170", socks=INK, skin=SKIN[1],
                  boot="#FFFFFF")


def _keeper(x: float, mirror: bool) -> Player:
    """The other team's goalkeeper: a bright teal kit so he stands apart from outfield players."""
    return Player(x, mirror, shirt="#18A999", shorts=INK, socks="#18A999", skin=SKIN[1],
                  boot=INK)


def bicycle_kick(color: str) -> Scene:
    """Striker: a cross comes in, an overhead kick sends it into the goal behind him."""
    s = Scene("cf", goal=True, flip=True)
    x = 132
    s.players["h"] = _hero(x, True, color)            # back to goal, facing the cross
    for pct in (0, 12):
        s.body("h", pct, x)
        s.stand("h", pct)
    s.body("h", 18, x + 1, HIP + 7, -10)
    s.pose("h", 18, tf=-35, sf=65, tb=-35, sb=65, af=-30, ab=30)
    s.body("h", 24, x + 1, HIP - 6, -80)
    s.pose("h", 24, tb=-110, sb=20, tf=15, sf=45, af=-80, ab=80)
    s.body("h", 30, x, HIP - 10, -150)
    s.pose("h", 30, tf=45, sf=35, tb=-45, sb=20, af=-95, ab=95)
    s.body("h", 34, x, HIP - 11, -168)
    s.pose("h", 34, tf=-45, sf=0, tb=40, sb=35)
    s.body("h", 38, x - 1, HIP - 8, -175)
    s.pose("h", 38, tf=-70, sf=8, tb=55, sb=40)
    s.body("h", 45, x - 2, HIP + 14, -125)
    s.body("h", 50, x - 3, GROUND - 12, -96)
    s.pose("h", 50, tf=-20, sf=30, tb=10, sb=40, af=-110, ab=120)
    s.body("h", 64, x - 3, GROUND - 12, -96)
    s.pose("h", 64, tf=-20, sf=30, tb=10, sb=40, af=-110, ab=120)
    s.body("h", 71, x)
    s.stand("h", 71)
    s.body("h", 75, x, HIP - 12)
    s.pose("h", 75, tf=-20, sf=40, tb=15, sb=50, af=-170, ab=170)
    s.body("h", 80, x)
    s.pose("h", 80, tf=0, sf=0, tb=0, sb=0, af=-165, ab=165)
    s.stand("h", 90)
    s.body("h", 100, x)
    # The cross loops in to just above the striker's head; the kick sends it into the net.
    for pct, bx, by in ((0, -10, 46), (8, 24, 22), (16, 60, 8), (24, 96, 4), (30, 126, 10),
                        (34, 150, 15)):
        s.ball(pct, bx, by)
    s.ball(41, GOAL_X + 6, 70)
    s.ball(44, GOAL_X + 16, 78)
    s.ball(50, GOAL_X + 13, GROUND - BALL_R)
    s.ball(60, GOAL_X + 9, GROUND - BALL_R)
    s.ball(100, GOAL_X + 9, GROUND - BALL_R)
    s.net(40, 0)
    s.net(43, 3)
    s.net(47, -1)
    s.net(50, 0)
    return s


def nutmeg(color: str) -> Scene:
    """Winger: dribbles at a defender, slips the ball through his legs and runs round him."""
    s = Scene("w")
    d = 150                                           # defender's spot
    s.players["o"] = _opponent(d, True)
    s.players["h"] = _hero(30, False, color)
    for pct in (0, 36):                              # wide, low blocking stance
        s.body("o", pct, d, HIP + 3, 8)
        s.pose("o", pct, tf=-20, sf=0, tb=20, sb=0, af=-35, ab=35)
    s.body("o", 42, d, HIP + 2, -6)                  # the ball is gone: he spins round...
    s.pose("o", 42, tf=-10, sf=10, tb=10, sb=10, af=-60, ab=60)
    s.body("o", 45, d + 2, HIP, 0, -1)
    s.body("o", 52, d + 4, GROUND - 5, 35, -1)        # ...and ends up sitting on the grass
    s.pose("o", 52, tf=-55, sf=0, tb=-48, sb=8, af=75, ab=60)
    s.body("o", 100, d + 4, GROUND - 5, 35, -1)
    s.pose("o", 100, tf=-55, sf=0, tb=-48, sb=8, af=75, ab=60)
    # Winger: approach with the ball, poke it through the legs, run round, collect, celebrate.
    s.body("h", 0, 30, HIP, 10)
    s.body("h", 30, 123, HIP, 10)
    s.run("h", 0, 30)
    s.body("h", 33, 126, HIP, 4)
    s.pose("h", 33, tf=-55, sf=0, tb=10, sb=30, af=-30, ab=30)
    s.body("h", 42, d, HIP - 4, 12)
    s.body("h", 54, 198, HIP, 12)
    s.run("h", 36, 54)
    s.body("h", 64, 236, HIP, 8)
    s.run("h", 57, 63)
    s.body("h", 68, 240)
    s.pose("h", 68, tf=-10, sf=0, tb=10, sb=0, af=-120, ab=120)
    s.body("h", 100, 240)
    s.pose("h", 100, af=-120, ab=120)
    for pct, bx in ((0, 46), (6, 57), (12, 69), (18, 86), (24, 102), (30, 138), (33, 143)):
        s.ball(pct, bx)
    s.ball(44, 200)
    s.ball(54, 213)
    s.ball(60, 238)
    s.ball(64, 252)
    s.ball(70, 256)
    return s


def sliding_tackle(color: str) -> Scene:
    """Centre-back: slides in from the right and wins the ball off a dribbling forward."""
    s = Scene("cb")
    s.players["o"] = _opponent(18, False)
    s.players["h"] = _hero(336, True, color)
    # Forward: dribbles right, the ball is taken, he trips over the leg and lands face down.
    s.body("o", 0, 18, HIP, 10)
    s.body("o", 38, 101, HIP, 10)
    s.run("o", 0, 36)
    s.body("o", 44, 140, HIP - 18, 45)
    s.pose("o", 44, tf=-60, sf=40, tb=40, sb=60, af=-120, ab=-90)
    s.body("o", 52, 178, GROUND - 7, 92)
    s.pose("o", 52, tf=-5, sf=20, tb=5, sb=30, af=-170, ab=-160)
    s.body("o", 100, 178, GROUND - 7, 92)
    s.pose("o", 100, tf=-5, sf=20, tb=5, sb=30, af=-170, ab=-160)
    # Centre-back: runs in, slides with the leading leg along the grass, gets up, fist up.
    s.body("h", 0, 336, HIP, 10)
    s.body("h", 24, 200, HIP, 12)
    s.run("h", 0, 24)
    s.body("h", 30, 176, GROUND - 14, -55)
    s.pose("h", 30, tf=-35, sf=0, tb=-60, sb=110, af=-50, ab=50)
    s.body("h", 38, 151, GROUND - 11, -65)
    s.pose("h", 38, tf=-25, sf=0, tb=-60, sb=110, af=-60, ab=40)
    s.body("h", 46, 144, GROUND - 11, -65)
    s.body("h", 58, 144, GROUND - 11, -65)
    s.pose("h", 58, tf=-25, sf=0, tb=-60, sb=110, af=-60, ab=40)
    s.body("h", 66, 134)
    s.pose("h", 66, tf=0, sf=0, tb=0, sb=0, af=10, ab=-10)
    s.body("h", 72, 134, HIP - 6)
    s.pose("h", 72, af=-170, ab=-10)
    s.body("h", 78, 134)
    s.body("h", 100, 134)
    s.pose("h", 100, af=-170, ab=-10)
    for pct, bx in ((0, 34), (8, 51), (16, 64), (24, 80), (32, 96), (38, 117)):
        s.ball(pct, bx)
    s.ball(43, 88, 40)
    s.ball(48, 56, 18)
    s.ball(54, 20, 30)
    s.ball(60, -15, 60)
    s.ball(100, -15, 60)
    return s


def _keeper_ready(s: Scene, pct: float, x: float) -> None:
    """Goalkeeper on his line: knees bent, arms out."""
    s.body("k", pct, x, HIP + 4, 6)
    s.pose("k", pct, tf=-18, sf=30, tb=14, sb=30, af=-45, ab=45)


def long_shot(color: str) -> Scene:
    """Central midfielder: takes a pass in his stride and drives it into the top corner."""
    s = Scene("cm", goal=True, flip=True)
    s.players["k"] = _keeper(276, True)
    s.players["h"] = _hero(70, False, color)
    for pct in (0, 32):
        _keeper_ready(s, pct, 276)
    s.body("k", 36, 270, GROUND - 10, 70)             # sent the wrong way: dives low...
    s.pose("k", 36, tf=-50, sf=10, tb=-30, sb=20, af=-150, ab=-120)
    s.body("k", 100, 270, GROUND - 10, 70)            # ...while the ball flies in up high
    s.pose("k", 100, tf=-50, sf=10, tb=-30, sb=20, af=-150, ab=-120)
    # Midfielder: waits, takes the pass forward, back-lift, strike, follow-through, celebrate.
    s.body("h", 0, 70)
    s.stand("h", 0)
    s.body("h", 18, 70)
    s.stand("h", 18)
    s.body("h", 27, 92, HIP, 10)
    s.run("h", 20, 26)
    s.body("h", 29, 95, HIP, 0)
    s.pose("h", 29, tf=45, sf=95, tb=-5, sb=10, af=-60, ab=40)
    s.body("h", 31, 97, HIP + 1, -6)
    s.pose("h", 31, tf=-28, sf=5, tb=0, sb=10, af=-80, ab=50)
    s.body("h", 34, 104, HIP - 6, -4)
    s.pose("h", 34, tf=-100, sf=20, tb=10, sb=30, af=-60, ab=60)
    s.body("h", 40, 110)
    s.stand("h", 40)
    s.body("h", 50, 150, HIP, 10)
    s.run("h", 42, 50)
    s.body("h", 56, 160)
    s.pose("h", 56, tf=-10, sf=0, tb=10, sb=0, af=-110, ab=110)
    s.body("h", 100, 160)
    s.pose("h", 100, tf=-10, sf=0, tb=10, sb=0, af=-110, ab=110)
    for pct, bx in ((0, -10), (10, 34), (20, 82), (24, 96), (28, 108), (30, 110)):
        s.ball(pct, bx)
    s.ball(31, 112)
    for pct, bx, by in ((33, 160, 66), (35.5, 225, 52), (38, GOAL_X + 3, 50),
                        (40, GOAL_X + 14, 55)):
        s.ball(pct, bx, by)
    s.ball(46, GOAL_X + 14, GROUND - BALL_R)
    s.ball(56, GOAL_X + 10, GROUND - BALL_R)
    s.ball(100, GOAL_X + 10, GROUND - BALL_R)
    s.net(37, 0)
    s.net(40, 4)
    s.net(44, -1)
    s.net(47, 0)
    return s


def volley(color: str) -> Scene:
    """Attacking midfielder: a cleared ball drops at the edge of the box; volleyed in low."""
    s = Scene("am", goal=True, flip=True)
    s.players["k"] = _keeper(276, True)
    s.players["h"] = _hero(118, False, color)
    for pct in (0, 34):
        _keeper_ready(s, pct, 276)
    s.body("k", 37, 276, HIP - 22, -6)               # jumps... and the low shot goes under him
    s.pose("k", 37, tf=-20, sf=50, tb=10, sb=60, af=-170, ab=170)
    s.body("k", 43, 276)
    s.stand("k", 43)
    s.body("k", 50, 276, HIP, 0, -1)                  # turns to watch it hit the net
    s.pose("k", 50, af=-150, ab=150)
    s.body("k", 100, 276, HIP, 0, -1)
    s.pose("k", 100, af=-150, ab=150)
    s.body("h", 0, 118)
    s.stand("h", 0)
    s.body("h", 16, 118)
    s.pose("h", 16, tf=-10, sf=20, tb=10, sb=20, af=-30, ab=30)
    s.body("h", 26, 118, HIP, -18)                    # eyes on the ball, leg cocked
    s.pose("h", 26, tf=35, sf=95, tb=-5, sb=10, af=-80, ab=70)
    s.body("h", 31, 119, HIP - 1, -15)                # strike: leg straight through the ball
    s.pose("h", 31, tf=-80, sf=0, tb=5, sb=10, af=-100, ab=80)
    s.body("h", 35, 122, HIP - 6, -20)
    s.pose("h", 35, tf=-105, sf=15, tb=10, sb=30, af=-90, ab=80)
    s.body("h", 42, 126)
    s.stand("h", 42)
    s.body("h", 50, 126, HIP - 14)
    s.pose("h", 50, tf=-30, sf=60, tb=20, sb=70, af=-175, ab=-20)
    s.body("h", 56, 126)
    s.pose("h", 56, tf=0, sf=0, tb=0, sb=0, af=-175, ab=-20)
    s.body("h", 100, 126)
    s.pose("h", 100, tf=0, sf=0, tb=0, sb=0, af=-175, ab=-20)
    for pct, bx, by in ((0, 210, -10), (10, 190, 10), (20, 166, 36), (27, 154, 52),
                        (31, 152, 56), (35, 215, 72), (38, GOAL_X + 4, 82),
                        (41, GOAL_X + 15, 86)):
        s.ball(pct, bx, by)
    s.ball(46, GOAL_X + 14, GROUND - BALL_R)
    s.ball(100, GOAL_X + 12, GROUND - BALL_R)
    s.net(37, 0)
    s.net(40, 4)
    s.net(44, -1)
    s.net(47, 0)
    return s


def overlap_cross(color: str) -> Scene:
    """Full-back: overlaps down the wing, whips in a cross, a teammate scores with a header."""
    s = Scene("fb", flip=True)
    s.players["t"] = _hero(268, False, color)         # the teammate waiting in the box
    s.players["h"] = _hero(10, False, color)
    s.body("h", 0, 10, HIP, 12)
    s.body("h", 28, 150, HIP, 12)
    s.run("h", 0, 28)
    s.body("h", 30, 156, HIP, 0)
    s.pose("h", 30, tf=40, sf=90, tb=-5, sb=10, af=-70, ab=50)
    s.body("h", 33, 160, HIP - 2, -12)
    s.pose("h", 33, tf=-85, sf=10, tb=0, sb=10, af=-90, ab=60)
    s.body("h", 38, 166)
    s.stand("h", 38)
    s.body("h", 60, 166)
    s.stand("h", 60)
    s.body("h", 64, 166)
    s.pose("h", 64, af=-170, ab=-10)
    s.body("h", 100, 166)
    s.pose("h", 100, af=-170, ab=-10)
    s.body("t", 0, 268)
    s.stand("t", 0)
    s.body("t", 38, 268, HIP + 6, 10)                 # crouch, jump, arch back, snap forward
    s.pose("t", 38, tf=-40, sf=80, tb=-30, sb=80, af=-20, ab=20)
    s.body("t", 44, 270, HIP - 12, -18)
    s.pose("t", 44, tf=-10, sf=60, tb=20, sb=70, af=-110, ab=110)
    s.body("t", 47, 272, HIP - 14, 22)
    s.pose("t", 47, tf=0, sf=40, tb=30, sb=60, af=-60, ab=60)
    s.body("t", 53, 276)
    s.stand("t", 53)
    s.body("t", 62, 290, HIP, 8)
    s.run("t", 54, 62)
    s.body("t", 66, 292, HIP - 10)
    s.pose("t", 66, tf=-30, sf=60, tb=20, sb=70, af=-170, ab=170)
    s.body("t", 70, 292)
    s.pose("t", 70, tf=0, sf=0, tb=0, sb=0, af=-170, ab=170)
    s.body("t", 100, 292)
    s.pose("t", 100, af=-170, ab=170)
    for pct in range(0, 30, 6):
        s.ball(pct, 24 + 140 * pct / 28)
    s.ball(30, 166)
    for pct, bx, by in ((33, 170, 82), (36, 196, 40), (40, 222, 16), (43, 244, 10),
                        (47, 262, 14), (50, 300, 34), (53, 340, 60)):
        s.ball(pct, bx, by)
    s.ball(100, 340, 60)
    return s


def interception(color: str) -> Scene:
    """Defensive midfielder: reads a pass, cuts it out with a lunge, then hits a long ball."""
    s = Scene("dm")
    s.players["o"] = _opponent(238, True)
    s.players["h"] = _hero(70, False, color)
    for pct in (0, 12):
        s.body("o", pct, 238)
        s.stand("o", pct)
    s.body("o", 15, 238, HIP, 4)
    s.pose("o", 15, tf=35, sf=80, tb=-5, sb=10, af=-40, ab=40)
    s.body("o", 18, 236, HIP, -4)
    s.pose("o", 18, tf=-55, sf=10, tb=0, sb=10, af=-50, ab=40)
    s.body("o", 24, 236)
    s.stand("o", 24)
    s.body("o", 34, 236)
    s.stand("o", 34)
    s.body("o", 40, 236)
    s.pose("o", 40, af=-150, ab=150)                  # hands on head
    s.body("o", 100, 236)
    s.pose("o", 100, af=-150, ab=150)
    s.body("h", 0, 70)
    s.stand("h", 0)
    s.body("h", 16, 70)
    s.stand("h", 16)
    s.body("h", 26, 108, HIP, 12)
    s.run("h", 17, 26)
    s.body("h", 30, 116, HIP + 7, 4)                  # the lunge: leading leg long and low
    s.pose("h", 30, tf=-75, sf=0, tb=35, sb=40, af=-70, ab=60)
    s.body("h", 36, 120)
    s.stand("h", 36)
    s.body("h", 42, 122, HIP, 0)
    s.pose("h", 42, tf=45, sf=95, tb=-5, sb=10, af=-60, ab=40)
    s.body("h", 45, 124, HIP, -10)
    s.pose("h", 45, tf=-90, sf=10, tb=0, sb=10, af=-80, ab=50)
    s.body("h", 52, 128)
    s.stand("h", 52)
    s.body("h", 56, 128)
    s.pose("h", 56, af=-95, ab=-10)                   # points where the pass went
    s.body("h", 100, 128)
    s.pose("h", 100, af=-95, ab=-10)
    s.ball(0, 224)
    s.ball(16, 224)
    s.ball(30, 150)
    s.ball(36, 138)
    s.ball(43, 138)
    for pct, bx, by in ((46, 160, 60), (49, 200, 24), (52, 250, 8), (56, 330, -12)):
        s.ball(pct, bx, by)
    s.ball(100, 330, -12)
    return s


SCENES = {"CB": sliding_tackle, "FB": overlap_cross, "DM": interception, "CM": long_shot,
          "AM": volley, "W": nutmeg, "CF": bicycle_kick}

STATIC_CSS = """
.fiq-kit.mv-has { height: auto; padding-top: 14px; overflow: hidden; }
.mv-scene { display: block; width: 100%; height: auto; }
.mv-stage { animation: mv-stage 6s linear infinite; }
@keyframes mv-stage { 0% { opacity: 0; } 4% { opacity: 1; } 90% { opacity: 1; }
  97% { opacity: 0; } 100% { opacity: 0; } }
.mv-spin { animation: mv-spin 0.5s linear infinite; }
@keyframes mv-spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) {
  .mv-scene * { animation: none !important; }
  .mv-ball { display: none; } }
"""


def scene_css(color: str = "#888888") -> str:
    """All keyframes for every scene (colours do not affect them)."""
    return STATIC_CSS + "\n".join(make(color).css() for make in SCENES.values())


MOVES_CSS = scene_css()


def move_scene(role: str, color: str, tint: str) -> str:
    """SVG scene for a role, or an empty string when the role has no move yet."""
    make = SCENES.get(role)
    return make(color).svg(tint) if make else ""
