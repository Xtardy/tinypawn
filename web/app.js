// TinyPawn in the browser: the board is drawn here, the moves are computed on the chip over Web Serial.
// Protocol (firmware/usb, engine/uci.c): uci / isready / position [startpos | fen F] moves ... / go -> bestmove.
import { Chess } from './vendor/chess.js';
import { flashBoard } from './flash.js';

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
let startFen = null;     // position the game started from (set up or imported), null = standard start
let editor = null;       // position editor: {pos: Chess, pick: 'wP' | 'x' | null}, null when playing
let flashing = false;    // direct esptool-js flash in progress
let gen = 0;             // bumped when the position changes behind the engine's back (new game, take back)
const pending = [];      // gen of each 'go' sent, in order: the chip answers them in order

// ------------------------------------------------------------------ serial link
const link = {
  port: null, reader: null, readDone: null, writing: Promise.resolve(),
  state: 'off',          // off | wait | ready | think | err
  uciOk: false,
  busy: false,           // connect() or disconnect() in progress
  manualOff: false,      // the user clicked Disconnect (e.g. to flash): no automatic reconnection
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

// Button: asks the browser for a port (the chooser needs this click). auto: a port the site was already
// allowed to use (page load, or the board plugged back in), opened without asking.
async function connect(auto = null) {
  if (!('serial' in navigator) || link.busy || link.port) return;
  link.busy = true;
  refreshButtons();
  try {
    let port = auto;
    if (!port) {
      try {
        port = await navigator.serial.requestPort();
      } catch (e) {
        if (e?.name !== 'NotFoundError') {
          setStatus('err', 'Serial access blocked by the browser');
          log('!', 'requestPort: ' + (e?.message || e));
        }
        return;  // user closed the chooser, or browser blocked Web Serial
      }
    }
    try {
      await port.open({ baudRate: 115200, bufferSize: 8192 });
    } catch (e) {
      // Silent when automatic: the port may simply be used by another tab or program.
      if (auto) { log('!', 'auto-connect: ' + e.message); return; }
      setStatus('err', 'Cannot open the port (already used by another program?)');
      log('!', e.message);
      return;
    }
    link.port = port;
    // DTR and RTS low = "run" on the usual auto-reset circuits: opening the port should not reboot the chip.
    try { await port.setSignals({ dataTerminalReady: false, requestToSend: false }); } catch { /* not supported */ }
    if (link.port !== port) return;  // unplugged while opening
    link.readDone = readLoop(port);
    handshake();
  } finally {
    link.busy = false;
    refreshButtons();
  }
}

async function disconnect(msg = 'Not connected') {
  if (link.busy && !link.port) return;
  const port = link.port;
  link.port = null;
  link.busy = true;
  clearInterval(link.helloTimer);
  pending.length = 0;
  lastThinkMs = lastWinprob = null;
  stopClock();
  refreshButtons();
  if (port) {
    try { await link.reader?.cancel(); } catch { /* already closed */ }
    try { await link.readDone; } catch { /* ignore */ }
    try { await link.writing; } catch { /* ignore */ }
    try { await port.close(); } catch { /* unplugged */ }
  }
  link.readDone = null;
  link.busy = false;
  setStatus('off', msg);
}

async function readLoop(port) {
  const decoder = new TextDecoder();
  let buf = '';
  let gotBytes = false;
  // Re-acquire a reader after recoverable UART errors (e.g. ESP8266 74880-baud boot garbage).
  const RECOVERABLE = new Set(['FramingError', 'BreakError', 'ParityError', 'BufferOverrunError']);
  while (port.readable && link.port === port) {
    const reader = port.readable.getReader();
    link.reader = reader;
    let doneStream = false;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) { doneStream = true; break; }
        if (value?.length) gotBytes = true;
        buf += decoder.decode(value, { stream: true });
        let i;
        while ((i = buf.search(/[\r\n]/)) >= 0) {
          const line = buf.slice(0, i).trim();
          buf = buf.slice(i + 1);
          if (line) onLine(line);
        }
        if (buf.length > 8192) buf = '';  // no newline in 8 KB: noise
      }
    } catch (e) {
      log('!', 'read: ' + (e?.message || e));
      if (!RECOVERABLE.has(e?.name)) break;
    } finally {
      reader.releaseLock();
      if (link.reader === reader) link.reader = null;
    }
    if (doneStream) break;
  }
  if (link.port === port) {
    const isFfCh340 = !gotBytes && /Firefox\//.test(navigator.userAgent) && port.getInfo?.().usbVendorId === 0x1a86;
    await disconnect(isFfCh340 ? 'Firefox CH340 driver bug' : 'Board disconnected');
    if (isFfCh340) {
      setStatus('err', 'Firefox CH340 driver bug');
      $('engine-name').innerHTML = 'Firefox closed the serial read stream immediately on this CH340 adapter '
        + '(<a href="https://bugzilla.mozilla.org/show_bug.cgi?id=2053974" target="_blank" rel="noopener">Mozilla bug 2053974</a>). '
        + 'Update the WCH CH340 driver (v4.0+) or use Chrome / Edge.';
    }
  }
}

// Repeats "uci" (then "isready") until the chip answers: it may be rebooting (opening the port can reset
// it, and the ESP8266 boot ROM prints garbage at another baud rate first).
function handshake() {
  link.name = '';
  link.uciOk = false;
  pending.length = 0;
  stopClock();
  $('thinking').textContent = '';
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
    send(link.uciOk ? 'isready' : 'uci');
  }, 1500);
}

function onLine(line) {
  log('<', line);
  const err = line.match(/^info string error: (.*)/);
  if (err) {
    if (/weights|RAM|partition/i.test(err[1])) {
      clearInterval(link.helloTimer);
      setStatus('err', 'Board found, engine not usable');
      $('engine-name').textContent = err[1];
    } else {
      $('thinking').textContent = 'Chip: ' + err[1];
    }
    return;
  }
  if (line.startsWith('id name ')) { link.name = line.slice(8); return; }
  if (line === 'uciok') {
    if (link.state === 'wait' && !link.uciOk) {
      link.uciOk = true;
      send('isready');
    }
    return;
  }
  if (line === 'readyok') {
    clearInterval(link.helloTimer);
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
    const elapsed = ((performance.now() - clockStart) / 1000).toFixed(1);
    if (pending.at(-1) === gen) $('thinking').textContent = `The chip is thinking... ${elapsed} s`;
    else if (engineTurn()) $('thinking').textContent = 'Finishing previous move...';
    if (performance.now() - clockStart > MOVE_TIMEOUT_MS) {
      stopClock();
      pending.length = 0;
      setStatus('err', 'The board stopped answering');
      $('thinking').textContent = 'No move after 60 s. Restart the board (serial log) or reconnect.';
    }
  }, 100);
  $('thinking').textContent = 'The chip is thinking...';
}
function stopClock() { clearInterval(clockTimer); clockTimer = null; }

function engineTurn() { return !game.isGameOver() && game.turn() !== human; }

function requestMove() {
  if (editor || !engineTurn()) return;
  if (pending.length) {
    $('thinking').textContent = 'Finishing previous move...';
    return;
  }
  if (link.state !== 'ready') return;
  // The chip clears its repetition hashes at every irreversible move (halfmove == 0), so sending from the
  // last one keeps the command short (well under the chip's 4 KB line buffer) on long games and PGNs.
  const hist = game.history({ verbose: true });
  let base = startFen ? 'position fen ' + startFen : 'position startpos';
  let tail = hist;
  for (let i = hist.length - 1; i >= 0; i--) {
    if (hist[i].after.split(' ')[4] === '0') {
      base = 'position fen ' + hist[i].after;
      tail = hist.slice(i + 1);
      break;
    }
  }
  send(base + (tail.length ? ' moves ' + tail.map((m) => m.lan).join(' ') : ''));
  send('go');
  pending.push(gen);
  lastThinkMs = lastWinprob = null;
  setStatus('think', 'Thinking');
  startClock();
}

function onBestMove(uci) {
  const thinkMs = lastThinkMs, winprob = lastWinprob;
  lastThinkMs = lastWinprob = null;
  const g = pending.shift();
  if (!pending.length) {
    stopClock();
    if (link.state === 'think') setStatus('ready', 'Connected');
  }
  if (g !== gen) {
    if (!pending.length) {
      $('thinking').textContent = '';
      requestMove();
    }
    return;
  }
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
  if (winprob !== null) engineWin = human === 'w' ? 1 - winprob : winprob;
  const parts = [];
  if (thinkMs !== null) parts.push(`${mv.san} in ${(thinkMs / 1000).toFixed(2)} s on the chip`);
  else parts.push(`${mv.san} (only legal move)`);
  if (winprob !== null) parts.push(`it gives itself ${Math.round(winprob * 100)} % winning chances`);
  $('thinking').textContent = parts.join(', ');
  afterMove();
}

// ------------------------------------------------------------------ game
function closePromo() { $('promo').hidden = true; }

function afterMove() {
  selected = null;
  save();
  render();
  requestMove();
}

function newGame() {
  const c = $('color').value;
  human = c === 'r' ? (Math.random() < 0.5 ? 'w' : 'b') : c;
  closePromo();
  closePanels();
  resetGame(null);
  gen++;
  lastMove = null;
  selected = null;
  engineWin = null;
  $('thinking').textContent = '';
  save();
  render();
  requestMove();
}

// The engine's first move cannot be taken back (it would just play it again).
function minHistory() { return startTurn() !== human ? 1 : 0; }
function startTurn() { return startFen ? startFen.split(' ')[1] : 'w'; }
function resetGame(fen) {
  if (fen) game.load(fen);
  else game.reset();
  startFen = fen;
}

function takeBack() {
  const minLen = minHistory();
  if (game.history().length <= minLen) return;
  closePromo();
  gen++;
  game.undo();
  while (game.history().length > minLen && game.turn() !== human) game.undo();
  const h = game.history({ verbose: true });
  lastMove = h.length ? { from: h.at(-1).from, to: h.at(-1).to } : null;
  selected = null;
  engineWin = null;
  $('thinking').textContent = '';
  save();
  render();
  requestMove();
}

function save() {
  try {
    localStorage.setItem(STORE, JSON.stringify({ human, startFen, moves: game.history({ verbose: true }).map((m) => m.lan) }));
  } catch { /* storage blocked or full */ }
}
function restore() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE));
    if (!s) return;
    human = s.human === 'b' ? 'b' : 'w';
    $('color').value = human;
    resetGame(typeof s.startFen === 'string' ? s.startFen : null);
    for (const u of s.moves) {
      const m = game.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] || undefined });
      lastMove = { from: m.from, to: m.to };
    }
  } catch {
    resetGame(null);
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
  const g = new Chess(startFen || undefined);
  for (const m of game.history()) g.move(m);
  if (startFen) {
    g.setHeader('SetUp', '1');
    g.setHeader('FEN', startFen);
  }
  g.setHeader('Event', 'TinyPawn over USB');
  g.setHeader('Date', new Date().toISOString().slice(0, 10).replaceAll('-', '.'));
  g.setHeader('White', human === 'w' ? 'Human' : eng);
  g.setHeader('Black', human === 'b' ? 'Human' : eng);
  g.setHeader('Result', pgnResult());
  let text = g.pgn().trimEnd();
  if (!text.endsWith(pgnResult())) text += (game.history().length ? ' ' : '\n\n') + pgnResult();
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
  const pos = editor ? editor.pos : game;
  board.classList.toggle('editing', !!editor);
  const tg = selected && !editor ? targets(selected) : [];
  const checkSq = !editor && game.inCheck() ? kingSquareIn(game, game.turn()) : null;
  const o = orientation();
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const sq = squareAt(r, c);
      const fileIdx = FILES.indexOf(sq[0]), rank = +sq[1];
      const el = document.createElement('div');
      el.className = 'sq ' + ((fileIdx + rank) % 2 ? 'd' : 'l');
      el.dataset.sq = sq;
      if (!editor && lastMove && (sq === lastMove.from || sq === lastMove.to)) el.classList.add('last');
      if (sq === selected) el.classList.add('sel');
      if (sq === checkSq) el.classList.add('check');
      const p = pos.get(sq);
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
  // A game set up with Black to move starts with "1... move"; the numbering follows the FEN.
  const h = startTurn() === 'b' ? ['...', ...game.history()] : game.history();
  ol.start = startFen ? Math.max(1, parseInt(startFen.split(' ')[5], 10) || 1) : 1;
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

function refreshButtons() {
  const h = game.history();
  $('undo').disabled = !!editor || h.length <= minHistory();
  $('pgn').disabled = !!editor || (!h.length && !startFen);
  $('reset').disabled = !link.port || link.busy || flashing;
  $('connect').disabled = !('serial' in navigator) || link.busy || flashing;
  if ($('flash-go')) $('flash-go').disabled = !('serial' in navigator) || flashing;
}

function humanCanMove() { return !editor && !game.isGameOver() && game.turn() === human; }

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
  if (editor) { editSquare(sq); return; }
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

// ------------------------------------------------------------------ set up a position, load a PGN or FEN
function closePanels() {
  $('importer').hidden = true;
  if (editor) { editor = null; $('editor').hidden = true; }
}

// Starts a game from FEN `fen` followed by the moves `lans` (UCI notation), with the colour chosen above.
function startFrom(fen, lans) {
  const c = $('color').value;
  human = c === 'r' ? (Math.random() < 0.5 ? 'w' : 'b') : c;
  closePromo();
  closePanels();
  resetGame(fen && fen !== new Chess().fen() ? fen : null);
  lastMove = null;
  for (const u of lans) {
    const m = game.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] || undefined });
    lastMove = { from: m.from, to: m.to };
  }
  gen++;
  selected = null;
  engineWin = null;
  $('thinking').textContent = '';
  save();
  render();
  requestMove();
}

// 7 columns: white pieces and the eraser on the first row, black pieces below.
const PALETTE = ['wK', 'wQ', 'wR', 'wB', 'wN', 'wP', 'x', 'bK', 'bQ', 'bR', 'bB', 'bN', 'bP'];
function drawPalette() {
  const pal = $('palette');
  pal.textContent = '';
  for (const id of PALETTE) {
    const b = document.createElement('button');
    if (id === 'x') {
      b.className = 'erase';
      b.textContent = '\u2716';
      b.title = 'Remove pieces';
    } else {
      b.style.backgroundImage = `url(pieces/${id}.svg)`;
      b.title = (id[0] === 'w' ? 'White ' : 'Black ')
        + { K: 'king', Q: 'queen', R: 'rook', B: 'bishop', N: 'knight', P: 'pawn' }[id[1]];
    }
    if (editor.pick === id) b.classList.add('on');
    b.onclick = () => { editor.pick = editor.pick === id ? null : id; drawPalette(); };
    pal.appendChild(b);
  }
}

function openEditor() {
  if (editor) { closePanels(); render(); requestMove(); return; }
  closePanels();
  closePromo();
  gen++;  // an answer still on its way is for the old position: dropped
  editor = { pos: new Chess(game.fen()), pick: 'wP' };
  selected = null;
  $('ed-turn').value = game.turn();
  $('ed-err').textContent = '';
  $('editor').hidden = false;
  $('thinking').textContent = '';
  drawPalette();
  render();
}

function editSquare(sq) {
  const { pos, pick } = editor;
  const cur = pos.get(sq);
  $('ed-err').textContent = '';
  if (!pick || pick === 'x' || (cur && cur.color + cur.type.toUpperCase() === pick)) {
    pos.remove(sq);
  } else {
    const piece = { color: pick[0], type: pick[1].toLowerCase() };
    if (piece.type === 'k') {  // one king per side: placing it moves it
      const k = kingSquareIn(pos, piece.color);
      if (k) pos.remove(k);
    }
    pos.remove(sq);
    pos.put(piece, sq);
  }
  render();
}

function kingSquareIn(pos, color) {
  for (const row of pos.board()) for (const p of row) if (p && p.type === 'k' && p.color === color) return p.square;
  return null;
}

// FEN of the edited board: castling rights when king and rook stand on their squares, no en passant.
function editorFen() {
  const pos = editor.pos;
  const at = (sq, id) => { const p = pos.get(sq); return p && p.color + p.type.toUpperCase() === id; };
  let castle = '';
  if (at('e1', 'wK') && at('h1', 'wR')) castle += 'K';
  if (at('e1', 'wK') && at('a1', 'wR')) castle += 'Q';
  if (at('e8', 'bK') && at('h8', 'bR')) castle += 'k';
  if (at('e8', 'bK') && at('a8', 'bR')) castle += 'q';
  return `${pos.fen().split(' ')[0]} ${$('ed-turn').value} ${castle || '-'} - 0 1`;
}

// Why a FEN cannot be played, or null.
function fenProblem(fen) {
  const f = fen.trim().split(/\s+/);
  if (f.length < 4) return 'A FEN has at least 4 fields (pieces, side to move, castling, en passant).';
  const placement = f[0];
  if ((placement.match(/K/g) || []).length !== 1 || (placement.match(/k/g) || []).length !== 1)
    return 'Each side needs exactly one king.';
  const ranks = placement.split('/');
  if (ranks.length === 8 && /p/i.test(ranks[0] + ranks[7])) return 'Pawns cannot stand on the first or last rank.';
  let g;
  try { g = new Chess(fen); } catch (e) { return e.message; }
  // The side that just moved cannot be left in check.
  const other = [...f];
  other[1] = f[1] === 'w' ? 'b' : 'w';
  other[3] = '-';
  try { if (new Chess(other.join(' ')).inCheck()) return 'The side that is not to move is in check.'; } catch { /* ignore */ }
  if (g.moves().length === 0) return g.inCheck() ? 'That position is already checkmate.' : 'That position is already stalemate.';
  if (g.isInsufficientMaterial()) return 'Insufficient material: that position is already a draw.';
  if (g.isDrawByFiftyMoves()) return '50-move rule: that position is already a draw.';
  return null;
}

function playEdited() {
  const fen = editorFen();
  const err = fenProblem(fen);
  if (err) { $('ed-err').textContent = err; return; }
  startFrom(new Chess(fen).fen(), []);
}

function openImporter() {
  const open = $('importer').hidden;
  closePromo();
  closePanels();
  render();
  requestMove();  // the editor may have paused the engine
  if (!open) return;
  $('imp-err').textContent = '';
  $('importer').hidden = false;
  $('imp-text').focus();
}

// A FEN (one line, 4 to 6 fields, 8 ranks) or a PGN (with or without headers, possibly with a FEN header).
function loadText() {
  const text = $('imp-text').value.trim();
  if (!text) return;
  const fields = text.split(/\s+/);
  if (!text.includes('\n') && fields.length >= 4 && fields.length <= 6 && fields[0].split('/').length === 8) {
    const fen = fields.length === 4 ? text + ' 0 1' : fields.length === 5 ? text + ' 1' : text;
    const err = fenProblem(fen);
    if (err) { $('imp-err').textContent = err; return; }
    startFrom(new Chess(fen).fen(), []);
    return;
  }
  const g = new Chess();
  try {
    g.loadPgn(text);
  } catch (e) {
    $('imp-err').textContent = 'Cannot read this PGN: ' + e.message;
    return;
  }
  const h = g.history({ verbose: true });
  const fen0 = h.length ? h[0].before : g.fen();
  if (!h.length && fen0 === new Chess().fen() && !g.getHeaders().FEN) {
    $('imp-err').textContent = 'No moves found in this text.';
    return;
  }
  if (g.getHeaders().FEN) {
    const err = fenProblem(fen0);
    if (err) { $('imp-err').textContent = err; return; }
  }
  if (g.isGameOver()) {
    $('imp-err').textContent = 'This game is already over: nothing left to play.';
    return;
  }
  startFrom(fen0, h.map((m) => m.lan));
}

$('edit').onclick = openEditor;
$('import').onclick = openImporter;
$('ed-play').onclick = playEdited;
$('ed-cancel').onclick = () => { closePanels(); gen++; render(); requestMove(); };
$('ed-clear').onclick = () => {
  editor.pos.clear();
  $('ed-err').textContent = '';
  render();
};
$('ed-start').onclick = () => {
  editor.pos.reset();
  $('ed-turn').value = 'w';
  $('ed-err').textContent = '';
  render();
};
$('imp-load').onclick = loadText;
$('imp-cancel').onclick = () => { closePanels(); render(); };

// ------------------------------------------------------------------ setup
$('connect').onclick = () => {
  link.manualOff = !!link.port;
  return link.port ? disconnect() : connect();  // not connect(event)
};
$('new').onclick = newGame;
$('undo').onclick = takeBack;
$('flip').onclick = () => { closePromo(); flip = !flip; render(); };
$('pgn').onclick = copyPgn;
$('color').onchange = () => {
  if (editor || !$('importer').hidden) return;
  if (!game.history().length) startFrom(startFen, []);
};
$('reset').onclick = async () => {
  const port = link.port;
  if (!port || link.busy) return;
  log('!', 'restarting the board');
  try {
    await port.setSignals({ dataTerminalReady: false, requestToSend: true });
    await new Promise((r) => setTimeout(r, 120));
    if (link.port !== port) return;  // native USB resets disconnect the port
    await port.setSignals({ dataTerminalReady: false, requestToSend: false });
  } catch (e) { log('!', e.message); }
  if (link.port !== port) return;
  gen++;
  handshake();
};

if ('serial' in navigator) {
  navigator.serial.addEventListener('disconnect', (e) => {
    if (e.target === link.port) disconnect('Board unplugged');
  });
  // A board the site already knows comes back (plugged in, or rebooted on native USB): reconnect to it.
  navigator.serial.addEventListener('connect', (e) => {
    if (!link.port && !link.manualOff) setTimeout(() => { if (!link.manualOff) connect(e.target); }, 300);
  });
} else {
  $('unsupported').hidden = false;
  $('connect').disabled = true;
}

// Direct Web Serial flasher (esptool-js 0.7.1), enabled when tools/build_web.sh sets data-install.
if (document.body.dataset.install && 'serial' in navigator) {
  $('install').hidden = false;
  $('flash-go').onclick = async () => {
    if (flashing) return;
    flashing = true;
    link.manualOff = true;
    const bar = $('flash-bar');
    const st = $('flash-status');
    bar.value = 0;
    bar.hidden = false;
    st.className = 'muted';
    st.hidden = false;
    st.textContent = 'Select the board serial port...';
    $('ff-flash').hidden = true;
    refreshButtons();
    try {
      const res = await flashBoard({
        includeWeights: $('flash-weights').checked,
        dioMode: $('flash-dio').checked,
        skipReset: $('flash-noreset').checked,
        beforeOpen: async () => { if (link.port) await disconnect('Flashing...'); },
        onStatus: (msg) => { st.textContent = msg; },
        onProgress: (pct) => { bar.value = pct; },
        onLog: (line) => log('F', line),
      });
      if (res.cancelled) {
        bar.hidden = true;
        st.hidden = true;
        return;
      }
      $('flash-noreset').checked = false;
      $('flash-noreset-wrap').hidden = true;
      if (res.resetOk) {
        st.textContent = `Installed ${res.label}! Connecting to the board...`;
        link.manualOff = false;
        setTimeout(() => { if (!link.port && !link.manualOff) connect(res.port); }, 700);
      } else {
        st.textContent = `Installed ${res.label}! Press RST once on the board, then click "Connect the board".`;
      }
    } catch (e) {
      bar.hidden = true;
      st.className = 'warn';
      st.textContent = 'Flash failed: ' + (e?.message || e);
      log('!', 'flash: ' + (e?.message || e));
      $('log-box').open = true;
      if (e?.needsManualBoot) {
        $('flash-noreset-wrap').hidden = false;
        $('flash-noreset').checked = true;
        $('ff-flash').hidden = false;
      }
    } finally {
      flashing = false;
      refreshButtons();
    }
  };
}

restore();
setStatus('off', 'Not connected');
render();
// Opens the board right away when the site was already allowed to use it (no click needed the second time).
if ('serial' in navigator) {
  navigator.serial.getPorts().then((ports) => {
    if (ports.length && !link.port) connect(ports[0]);
  }).catch(() => { /* not allowed here */ });
}

// Live GitHub star count for the header card and bottom banner (cached per tab, silent if offline).
(async () => {
  const els = [...document.querySelectorAll('.gh-count')];
  if (!els.length) return;
  const show = (n) => {
    if (!Number.isFinite(n)) return;
    const txt = n >= 1000 ? (n / 1000).toFixed(1).replace(/\.0$/, '') + 'k' : String(n);
    for (const el of els) { el.textContent = txt; el.hidden = false; }
  };
  try {
    const cached = sessionStorage.getItem('tinypawn-stars');
    if (cached !== null) { show(+cached); return; }
    const r = await fetch('https://api.github.com/repos/Xtardy/tinypawn', { headers: { Accept: 'application/vnd.github+json' } });
    if (!r.ok) return;
    const { stargazers_count: n } = await r.json();
    if (typeof n === 'number') {
      try { sessionStorage.setItem('tinypawn-stars', String(n)); } catch { /* ignore */ }
      show(n);
    }
  } catch { /* offline */ }
})();
