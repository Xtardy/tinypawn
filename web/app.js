// TinyPawn in the browser: the board is drawn here, the moves are computed on the chip over Web Serial.
// Protocol (firmware/usb, engine/uci.c): uci / isready / position startpos moves ... / go -> bestmove.
import { Chess } from './vendor/chess.js';

const $ = (id) => document.getElementById(id);
const FILES = 'abcdefgh';
const STORE = 'tinypawn-game';
const HANDSHAKE_MS = 20000;   // the S3 copies 6 MB of weights into PSRAM at boot
const MOVE_TIMEOUT_MS = 60000;

const game = new Chess();
let human = 'w';         // colour played by the user
let flip = false;        // user toggle, on top of the automatic orientation
let selected = null;     // selected square
let lastMove = null;     // {from, to}
let engineWin = null;    // engine's estimate for White, 0..1
let gen = 0;             // bumped when the position changes behind the engine's back (new game, take back)
const pending = [];      // gen of each 'go' sent, in order: the chip answers them in order

// ------------------------------------------------------------------ serial link
const link = {
  port: null, reader: null, closed: null, writing: Promise.resolve(),
  state: 'off',          // off | wait | ready | think | err
  name: '',
  helloTimer: null,
};

function log(dir, text) {
  const el = $('log');
  el.textContent += `${dir} ${text}\n`;
  const lines = el.textContent.split('\n');
  if (lines.length > 400) el.textContent = lines.slice(-400).join('\n');
  el.scrollTop = el.scrollHeight;
}

function setStatus(state, text) {
  link.state = state;
  const s = $('status');
  s.className = 'pill ' + ({ off: 'off', wait: 'busy', think: 'busy', ready: 'ok', err: 'err' })[state];
  s.textContent = text;
  $('connect').textContent = link.port ? 'Disconnect' : 'Connect the board';
  $('install').classList.toggle('blocked', !!link.port);
  refreshButtons();
}

function send(line) {
  log('>', line);
  const data = new TextEncoder().encode(line + '\n');
  link.writing = link.writing.then(async () => {
    if (!link.port?.writable) return;
    const w = link.port.writable.getWriter();
    try { await w.write(data); } finally { w.releaseLock(); }
  }).catch((e) => log('!', 'write failed: ' + e.message));
  return link.writing;
}

async function connect() {
  if (!('serial' in navigator)) return;
  let port;
  try {
    port = await navigator.serial.requestPort();
  } catch { return; }  // the user closed the chooser
  try {
    await port.open({ baudRate: 115200, bufferSize: 8192 });
  } catch (e) {
    setStatus('err', 'Cannot open the port (already used by another program?)');
    log('!', e.message);
    return;
  }
  link.port = port;
  // DTR and RTS low = "run" on the usual auto-reset circuits: opening the port should not reboot the chip.
  try { await port.setSignals({ dataTerminalReady: false, requestToSend: false }); } catch { /* not supported */ }
  readLoop(port);
  handshake();
}

async function disconnect(msg = 'Not connected') {
  const port = link.port;
  link.port = null;
  clearInterval(link.helloTimer);
  pending.length = 0;
  stopClock();
  if (port) {
    try { await link.reader?.cancel(); } catch { /* already closed */ }
    try { await link.closed; } catch { /* ignore */ }
    try { await link.writing; } catch { /* ignore */ }
    try { await port.close(); } catch { /* unplugged */ }
  }
  setStatus('off', msg);
}

async function readLoop(port) {
  const decoder = new TextDecoderStream();
  link.closed = port.readable.pipeTo(decoder.writable).catch(() => {});
  const reader = decoder.readable.getReader();
  link.reader = reader;
  let buf = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value;
      let i;
      while ((i = buf.search(/[\r\n]/)) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (line) onLine(line);
      }
      if (buf.length > 8192) buf = '';  // no newline in 8 KB: noise
    }
  } catch (e) {
    log('!', 'read: ' + e.message);
  } finally {
    reader.releaseLock();
  }
  if (link.port === port) disconnect('Board disconnected');
}

// Repeats "uci" until the chip answers: it may be rebooting (opening the port can reset it, and the
// ESP8266 boot ROM prints garbage at another baud rate first).
function handshake() {
  link.name = '';
  pending.length = 0;
  stopClock();
  setStatus('wait', 'Waiting for the board...');
  const t0 = Date.now();
  clearInterval(link.helloTimer);
  send('uci');
  link.helloTimer = setInterval(() => {
    if (Date.now() - t0 > HANDSHAKE_MS) {
      clearInterval(link.helloTimer);
      setStatus('err', 'No answer from the board');
      $('engine-name').innerHTML = 'Is the <b>USB firmware</b> on it? The Lichess firmware does not talk over USB. '
        + 'See "First time?" below, and the serial log.';
      return;
    }
    send('uci');
  }, 1500);
}

function onLine(line) {
  log('<', line);
  const err = line.match(/^info string error: (.*)/);
  if (err) {
    if (/weights|RAM/.test(err[1])) {
      setStatus('err', 'Board found, engine not usable');
      $('engine-name').textContent = err[1];
    } else {
      $('thinking').textContent = 'Chip: ' + err[1];
    }
    return;
  }
  if (line.startsWith('id name ')) { link.name = line.slice(8); return; }
  if (line === 'uciok') {
    clearInterval(link.helloTimer);
    if (link.state === 'wait') send('isready');
    return;
  }
  if (line === 'readyok') {
    if (link.state !== 'wait') return;
    setStatus('ready', 'Connected');
    $('engine-name').textContent = link.name ? `Opponent: ${link.name}` : '';
    requestMove();
    return;
  }
  // A reboot (unplug, reset button) shows the boot banner: start over.
  if (/^info string .* ready$/.test(line) && link.state !== 'wait') { handshake(); return; }
  const info = line.match(/^info depth .* time (\d+)/);
  if (info) { lastThinkMs = +info[1]; return; }
  const wp = line.match(/^info string winprob (\d+)/);
  if (wp) { lastWinprob = +wp[1] / 1000; return; }
  const bm = line.match(/^bestmove (\S+)/);
  if (bm) onBestMove(bm[1]);
}

// ------------------------------------------------------------------ engine turns
let lastThinkMs = null, lastWinprob = null, clockTimer = null, clockStart = 0;

function startClock() {
  clockStart = performance.now();
  clearInterval(clockTimer);
  clockTimer = setInterval(() => {
    $('thinking').textContent = `The chip is thinking... ${((performance.now() - clockStart) / 1000).toFixed(1)} s`;
    if (performance.now() - clockStart > MOVE_TIMEOUT_MS) {
      stopClock();
      setStatus('err', 'The board stopped answering');
      $('thinking').textContent = 'No move after 60 s. Restart the board (serial log) or reconnect.';
    }
  }, 100);
  $('thinking').textContent = 'The chip is thinking...';
}
function stopClock() { clearInterval(clockTimer); clockTimer = null; }

function engineTurn() { return !game.isGameOver() && game.turn() !== human; }

function requestMove() {
  if (!(link.state === 'ready') || !engineTurn() || pending.includes(gen)) return;
  const moves = game.history({ verbose: true }).map((m) => m.lan);
  send('position startpos' + (moves.length ? ' moves ' + moves.join(' ') : ''));
  send('go');
  pending.push(gen);
  lastThinkMs = lastWinprob = null;
  setStatus('think', 'Thinking');
  startClock();
}

function onBestMove(uci) {
  const g = pending.shift();
  if (!pending.length) stopClock();
  if (link.state === 'think' && !pending.length) setStatus('ready', 'Connected');
  if (g !== gen) { requestMove(); return; }  // answer to a position that no longer exists
  if (uci === '0000' || !engineTurn()) { render(); return; }
  let mv = null;
  try {
    mv = game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] || undefined });
  } catch { /* illegal */ }
  if (!mv) {
    $('thinking').textContent = `The chip sent an illegal move (${uci}).`;
    return;
  }
  lastMove = { from: mv.from, to: mv.to };
  if (lastWinprob !== null) engineWin = human === 'w' ? 1 - lastWinprob : lastWinprob;
  const parts = [];
  if (lastThinkMs !== null) parts.push(`${mv.san} in ${(lastThinkMs / 1000).toFixed(2)} s on the chip`);
  else parts.push(`${mv.san} (only legal move)`);
  if (lastWinprob !== null) parts.push(`it gives itself ${Math.round(lastWinprob * 100)} % winning chances`);
  $('thinking').textContent = parts.join(', ');
  afterMove();
}

// ------------------------------------------------------------------ game
function afterMove() {
  selected = null;
  save();
  render();
  requestMove();
}

function newGame() {
  const c = $('color').value;
  human = c === 'r' ? (Math.random() < 0.5 ? 'w' : 'b') : c;
  game.reset();
  gen++;
  lastMove = null;
  selected = null;
  engineWin = null;
  stopClock();
  $('thinking').textContent = '';
  save();
  render();
  requestMove();
}

function takeBack() {
  if (!game.history().length) return;
  gen++;
  stopClock();
  if (link.state === 'think') setStatus('ready', 'Connected');
  game.undo();
  while (game.history().length && game.turn() !== human) game.undo();
  const h = game.history({ verbose: true });
  lastMove = h.length ? { from: h.at(-1).from, to: h.at(-1).to } : null;
  selected = null;
  $('thinking').textContent = '';
  save();
  render();
  requestMove();  // human plays Black and took back everything: the engine opens again
}

function save() {
  localStorage.setItem(STORE, JSON.stringify({ human, moves: game.history({ verbose: true }).map((m) => m.lan) }));
}
function restore() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE));
    if (!s) return;
    human = s.human === 'b' ? 'b' : 'w';
    $('color').value = human;
    for (const u of s.moves) {
      const m = game.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] || undefined });
      lastMove = { from: m.from, to: m.to };
    }
  } catch {
    game.reset();
    lastMove = null;
  }
}

function resultText() {
  if (!game.isGameOver()) return '';
  if (game.isCheckmate()) return game.turn() === human ? 'Checkmate. TinyPawn wins.' : 'Checkmate. You win!';
  if (game.isStalemate()) return 'Draw by stalemate.';
  if (game.isThreefoldRepetition()) return 'Draw by threefold repetition.';
  if (game.isInsufficientMaterial()) return 'Draw: insufficient material.';
  return 'Draw (50-move rule).';
}

function pgnResult() {
  if (!game.isGameOver()) return '*';
  if (game.isCheckmate()) return game.turn() === 'w' ? '0-1' : '1-0';
  return '1/2-1/2';
}

async function copyPgn() {
  const eng = link.name || 'TinyPawn';
  const g = new Chess();
  for (const m of game.history()) g.move(m);
  g.setHeader('Event', 'TinyPawn over USB');
  g.setHeader('Date', new Date().toISOString().slice(0, 10).replaceAll('-', '.'));
  g.setHeader('White', human === 'w' ? 'Human' : eng);
  g.setHeader('Black', human === 'b' ? 'Human' : eng);
  g.setHeader('Result', pgnResult());
  let text = g.pgn();
  if (!text.trim().endsWith(pgnResult())) text += ' ' + pgnResult();
  try {
    await navigator.clipboard.writeText(text);
    $('thinking').textContent = 'PGN copied to the clipboard.';
  } catch {
    log('!', text);
    $('thinking').textContent = 'Clipboard blocked: the PGN is in the serial log.';
  }
}

// ------------------------------------------------------------------ board drawing and input
function orientation() { return (human === 'b') !== flip ? 'b' : 'w'; }

function squareAt(r, c) {  // display row/col -> square name
  const o = orientation();
  const file = o === 'w' ? c : 7 - c, rank = o === 'w' ? 7 - r : r;
  return FILES[file] + (rank + 1);
}

function targets(sq) {
  return game.moves({ square: sq, verbose: true });
}

function render() {
  const board = $('board');
  board.textContent = '';
  const tg = selected ? targets(selected) : [];
  const checkSq = game.inCheck() ? kingSquare(game.turn()) : null;
  const o = orientation();
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const sq = squareAt(r, c);
      const fileIdx = FILES.indexOf(sq[0]), rank = +sq[1];
      const el = document.createElement('div');
      el.className = 'sq ' + ((fileIdx + rank) % 2 ? 'd' : 'l');
      el.dataset.sq = sq;
      if (lastMove && (sq === lastMove.from || sq === lastMove.to)) el.classList.add('last');
      if (sq === selected) el.classList.add('sel');
      if (sq === checkSq) el.classList.add('check');
      const p = game.get(sq);
      if (tg.some((m) => m.to === sq)) el.classList.add('target', ...(p ? ['occ'] : []));
      if (p) {
        const pc = document.createElement('div');
        pc.className = 'pc';
        pc.style.backgroundImage = `url(pieces/${p.color}${p.type.toUpperCase()}.svg)`;
        el.appendChild(pc);
      }
      if (r === 7) addCoord(el, 'f', sq[0]);
      if (c === 0) addCoord(el, 'r', sq[1]);
      board.appendChild(el);
    }
  }
  // Moves list
  const ol = $('moves');
  ol.textContent = '';
  const h = game.history();
  for (let i = 0; i < h.length; i += 2) {
    const li = document.createElement('li');
    for (const san of h.slice(i, i + 2)) {
      const s = document.createElement('span');
      s.textContent = san;
      li.appendChild(s);
    }
    ol.appendChild(li);
  }
  ol.scrollTop = ol.scrollHeight;
  const res = resultText();
  $('result').hidden = !res;
  $('result').textContent = res;
  $('eval-fill').style.height = `${Math.round((engineWin ?? 0.5) * 100)}%`;
  $('eval').classList.toggle('flipped', o === 'b');
  refreshButtons();
}

function addCoord(el, cls, text) {
  const s = document.createElement('span');
  s.className = 'coord ' + cls;
  s.textContent = text;
  el.appendChild(s);
}

function kingSquare(color) {
  for (const row of game.board()) for (const p of row) if (p && p.type === 'k' && p.color === color) return p.square;
  return null;
}

function refreshButtons() {
  $('undo').disabled = !game.history().length;
  $('pgn').disabled = !game.history().length;
  $('reset').disabled = !link.port;
}

function humanCanMove() { return !game.isGameOver() && game.turn() === human; }

function tryMove(from, to) {
  const ms = targets(from).filter((m) => m.to === to);
  if (!ms.length) return false;
  if (ms.some((m) => m.promotion)) {
    askPromotion((piece) => {
      const mv = game.move({ from, to, promotion: piece });
      lastMove = { from: mv.from, to: mv.to };
      afterMove();
    });
    return true;
  }
  const mv = game.move({ from, to });
  lastMove = { from: mv.from, to: mv.to };
  afterMove();
  return true;
}

function askPromotion(done) {
  const box = $('promo');
  box.textContent = '';
  for (const t of ['q', 'r', 'b', 'n']) {
    const b = document.createElement('button');
    b.style.backgroundImage = `url(pieces/${human}${t.toUpperCase()}.svg)`;
    b.title = { q: 'Queen', r: 'Rook', b: 'Bishop', n: 'Knight' }[t];
    b.onclick = () => { box.hidden = true; done(t); };
    box.appendChild(b);
  }
  const cancel = (e) => { if (e.target === box) { box.hidden = true; selected = null; render(); } };
  box.onclick = cancel;
  box.hidden = false;
}

// Click-click and drag-and-drop, with pointer events (mouse, pen and touch).
let drag = null;  // {from, el, x0, y0, moved}

function sqFromPoint(x, y) {
  const el = document.elementsFromPoint(x, y).find((e) => e.dataset?.sq);
  return el ? el.dataset.sq : null;
}

$('board').addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  const sqEl = e.target.closest('.sq');
  if (!sqEl) return;
  const sq = sqEl.dataset.sq;
  const p = game.get(sq);
  if (selected && selected !== sq && tryMove(selected, sq)) return;
  if (p && p.color === human && humanCanMove()) {
    selected = sq;
    render();
    const pc = document.querySelector(`.sq[data-sq="${sq}"] .pc`);
    drag = { from: sq, el: pc, x0: e.clientX, y0: e.clientY, moved: false };
    $('board').setPointerCapture(e.pointerId);
  } else if (selected) {
    selected = null;
    render();
  }
});

$('board').addEventListener('pointermove', (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x0, dy = e.clientY - drag.y0;
  if (!drag.moved && Math.hypot(dx, dy) < 4) return;
  drag.moved = true;
  drag.el.classList.add('drag');
  drag.el.style.transform = `translate(${dx}px, ${dy}px)`;
});

$('board').addEventListener('pointerup', (e) => {
  if (!drag) return;
  const d = drag;
  drag = null;
  if (!d.moved) return;  // a click: the piece stays selected
  const to = sqFromPoint(e.clientX, e.clientY);
  if (!(to && to !== d.from && tryMove(d.from, to))) {
    d.el.classList.remove('drag');
    d.el.style.transform = '';
    if (to !== d.from) { selected = null; render(); }
  }
});

$('board').addEventListener('pointercancel', () => {
  if (drag) { drag = null; render(); }
});

// ------------------------------------------------------------------ setup
$('connect').onclick = () => (link.port ? disconnect() : connect());
$('new').onclick = newGame;
$('undo').onclick = takeBack;
$('flip').onclick = () => { flip = !flip; render(); };
$('pgn').onclick = copyPgn;
$('color').onchange = () => { if (!game.history().length) newGame(); };
$('reset').onclick = async () => {
  if (!link.port) return;
  log('!', 'restarting the board');
  try {
    await link.port.setSignals({ dataTerminalReady: false, requestToSend: true });
    await new Promise((r) => setTimeout(r, 120));
    await link.port.setSignals({ dataTerminalReady: false, requestToSend: false });
  } catch (e) { log('!', e.message); }
  gen++;
  handshake();
};

if ('serial' in navigator) {
  navigator.serial.addEventListener('disconnect', (e) => {
    if (e.target === link.port) disconnect('Board unplugged');
  });
} else {
  $('unsupported').hidden = false;
  $('connect').disabled = true;
}

// One-click install, only when the site ships the firmware (tools/build_web.sh sets data-install).
if (document.body.dataset.install && 'serial' in navigator) {
  $('install').hidden = false;
  import('https://unpkg.com/esp-web-tools@10/dist/web/install-button.js?module').catch(() => {
    $('install').hidden = true;
  });
}

restore();
setStatus('off', 'Not connected');
render();
