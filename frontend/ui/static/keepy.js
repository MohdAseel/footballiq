/* Keepy-up mini game for the sidebar mascot.
 *
 * Idle: the footballer juggles on his own (CSS animation in freestyler.svg).
 * Tap the ball: the player stops and the visitor takes over. Every tap on the ball sends it up and
 * scores a point; tapping off-centre pushes it sideways. Gravity grows every five touches. When
 * the ball reaches the ground the round ends and the player goes back to freestyling.
 * Keyboard: focus the stage, then Space or Enter kicks the ball while it falls in the lower half.
 */
(() => {
  const BEST_KEY = "fiq-keepy-best";
  const BASE_GRAVITY = 1400;     // px/s^2
  const KICK_HEIGHT = 135;       // px a centred kick lifts the ball
  const BALL_R = 9;              // px
  const HIT_R = 34;              // px, generous so it works on touch screens
  const CHEERS = { 5: "Nice touch!", 10: "Skills!", 20: "The crowd is on its feet",
                   30: "Freestyle legend", 50: "Unreal!" };

  const readBest = () => {
    try { return parseInt(window.localStorage.getItem(BEST_KEY) || "0", 10) || 0; }
    catch (e) { return 0; }
  };
  const writeBest = (value) => {
    try { window.localStorage.setItem(BEST_KEY, String(value)); } catch (e) { /* private mode */ }
  };

  const decodeAssets = () => {
    try {
      const bytes = Uint8Array.from(atob(window.FIQ_KEEPY_B64 || ""), (c) => c.charCodeAt(0));
      return JSON.parse(new TextDecoder().decode(bytes));
    } catch (e) { return {}; }
  };

  function init(root) {
    root.dataset.ready = "1";
    const stage = root.querySelector(".fk-stage");
    const assets = decodeAssets();
    if (!stage.querySelector(":scope > svg") && assets.player) stage.insertAdjacentHTML("beforeend", assets.player);
    const gameBall = root.querySelector(".fk-game-ball");
    if (!gameBall.firstElementChild && assets.ball) gameBall.innerHTML = assets.ball;
    const svg = stage.querySelector(":scope > svg");
    const animBall = root.querySelector(".fk-ball");
    const ball = root.querySelector(".fk-game-ball");
    const score = root.querySelector(".fk-score");
    const label = root.querySelector(".fk-label");
    const msg = root.querySelector(".fk-msg");
    let state = "idle";
    let best = readBest();
    let x = 0, y = 0, vx = 0, vy = 0, spin = 0, hits = 0, bounces = 0, last = 0, lastKick = 0;
    let shift = 0;                 // px the player has moved sideways to follow the ball
    let frame = 0;                 // id of the pending animation frame (one loop at a time)
    const FOOT_OFFSET = 26;        // px from the player's centre to the kicking foot

    const floorY = () => stage.clientHeight - 6 - BALL_R;
    const gravity = () => BASE_GRAVITY * Math.min(2.2, 1 + 0.06 * Math.floor(hits / 5));

    const showIdle = () => {
      score.textContent = "";
      msg.textContent = "";
      label.textContent = best > 0 ? `Tap the ball to play · best ${best}` : "Tap the ball to play";
    };
    const say = (text) => {
      msg.textContent = text;
      msg.classList.remove("fk-pop");
      void msg.offsetWidth;            // restart the CSS animation
      msg.classList.add("fk-pop");
    };
    const react = () => {
      const h = stage.clientHeight;
      const move = y > h - 62 ? "fk-r-foot" : y > h - 112 ? "fk-r-knee" : "fk-r-head";
      root.classList.remove("fk-r-foot", "fk-r-knee", "fk-r-head");
      void svg.getBoundingClientRect();
      root.classList.add(move);
    };
    const draw = () => {
      ball.style.transform = `translate(${x - BALL_R}px, ${y - BALL_R}px) rotate(${spin}deg)`;
    };

    const kick = (px) => {
      const now = performance.now();
      if (now - lastKick < 110) return;  // ignore double taps
      lastKick = now;
      vy = -Math.sqrt(2 * gravity() * (KICK_HEIGHT + Math.random() * 25));
      vx = Math.max(-240, Math.min(240, vx * 0.35 + (x - px) * 9));
      hits += 1;
      score.textContent = String(hits);
      label.textContent = hits === 1 ? "kick-up" : "kick-ups";
      if (CHEERS[hits]) say(CHEERS[hits]);
      react();
    };

    const start = (px, py) => {
      const sr = stage.getBoundingClientRect();
      const br = animBall.getBoundingClientRect();
      x = br.left - sr.left + br.width / 2;
      y = br.top - sr.top + br.height / 2;
      vx = 0; vy = 0; hits = 0; bounces = 0;
      state = "play";
      root.classList.add("fk-game");
      ball.hidden = false;
      draw();
      kick(px === undefined ? x : px);
      last = performance.now();
      cancelAnimationFrame(frame);   // never run two physics loops at once
      frame = requestAnimationFrame(step);
    };

    const end = () => {
      state = "over";
      if (hits > best) { best = hits; writeBest(best); say(`New best: ${hits}`); }
      else say(hits === 1 ? "Missed! 1 kick-up" : `Missed! ${hits} kick-ups`);
      window.setTimeout(() => {
        if (!root.isConnected) return;
        state = "idle";
        ball.hidden = true;
        root.classList.remove("fk-game", "fk-r-foot", "fk-r-knee", "fk-r-head");
        shift = 0;
        svg.style.translate = "";
        showIdle();
      }, 1700);
    };

    function step(now) {
      if (!root.isConnected || state === "idle") return;
      const dt = Math.min(0.033, (now - last) / 1000);
      last = now;
      const w = stage.clientWidth;
      vy += gravity() * dt;
      x += vx * dt;
      y += vy * dt;
      spin += vx * dt * 4;
      if (x < BALL_R) { x = BALL_R; vx = Math.abs(vx) * 0.7; }
      if (x > w - BALL_R) { x = w - BALL_R; vx = -Math.abs(vx) * 0.7; }
      if (y < BALL_R) { y = BALL_R; vy = Math.abs(vy) * 0.4; }
      if (y > floorY()) {
        y = floorY();
        vx *= 0.7;
        vy = -Math.abs(vy) * 0.38;
        bounces += 1;
        if (state === "play") end();
        if (bounces > 3 || Math.abs(vy) < 40) vy = 0;
      }
      if (state === "play") {        // shuffle under the ball, within the stage
        const target = Math.max(-w / 2 + 50, Math.min(w / 2 - 70, x - w / 2 - FOOT_OFFSET));
        shift += (target - shift) * Math.min(1, dt * 5);
        svg.style.translate = `calc(-50% + ${shift.toFixed(1)}px) 0`;
      }
      draw();
      frame = requestAnimationFrame(step);
    }

    stage.addEventListener("pointerdown", (event) => {
      const sr = stage.getBoundingClientRect();
      const px = event.clientX - sr.left;
      const py = event.clientY - sr.top;
      if (state === "idle") {
        const br = animBall.getBoundingClientRect();
        const bx = br.left - sr.left + br.width / 2;
        const by = br.top - sr.top + br.height / 2;
        if (Math.hypot(px - bx, py - by) < HIT_R + 6) start(px, py);
      } else if (state === "play" && Math.hypot(px - x, py - y) < HIT_R) {
        kick(px);
      }
    });
    stage.addEventListener("keydown", (event) => {
      if (event.key !== " " && event.key !== "Enter") return;
      event.preventDefault();
      if (state === "idle") start();
      else if (state === "play" && vy > 0 && y > stage.clientHeight * 0.45) {
        kick(x + (Math.random() - 0.5) * 8);
      }
    });
    showIdle();
  }

  document.querySelectorAll(".fiq-keepy:not([data-ready])").forEach(init);
})();
