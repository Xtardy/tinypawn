// Direct Web Serial flasher for TinyPawn using Espressif's esptool-js (0.7.1).
// Auto-detects ESP8266 (David) vs ESP32-S3 (Goliath), isolates port.readable from Firefox
// framing errors / reader.cancel() quirks, and supports firmware-only updates.

const ESPTOOL_URLS = [
  'https://cdn.jsdelivr.net/npm/esptool-js@0.7.1/bundle.js',
  'https://unpkg.com/esptool-js@0.7.1/bundle.js',
];

const RECOVERABLE_READ = new Set(['FramingError', 'BreakError', 'ParityError', 'BufferOverrunError']);

let esptoolMod = null;
async function loadEsptool() {
  if (esptoolMod) return esptoolMod;
  let lastErr;
  for (const url of ESPTOOL_URLS) {
    try {
      esptoolMod = await import(url);
      return esptoolMod;
    } catch (e) {
      lastErr = e;
    }
  }
  throw new Error('Could not load esptool-js from CDN: ' + (lastErr?.message || lastErr));
}

function chipKeyFromName(name) {
  const s = (name || '').toUpperCase();
  if (s.includes('8266')) return 'ESP8266';
  if (s.includes('S3')) return 'ESP32-S3';
  return null;
}

// Wraps a Web SerialPort so esptool-js never loses the stream on recoverable UART errors
// (ESP8266 74880-baud boot garbage) or on Firefox's reader.cancel() behavior.
function wrapPort(port, onLog) {
  let opened = false;
  let realReader = null;
  let pumpDone = Promise.resolve();
  let outStream = null;
  let outCtrl = null;
  let chunks = [];
  let rxTotal = 0;

  async function pump() {
    while (opened && port.readable) {
      const reader = port.readable.getReader();
      realReader = reader;
      let ended = false;
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) { ended = true; break; }
          if (!value || !value.length) continue;
          rxTotal += value.length;
          if (outCtrl) {
            try {
              outCtrl.enqueue(value);
            } catch {
              outCtrl = null;
              outStream = null;
              chunks.push(value);
            }
          } else {
            chunks.push(value);
            if (chunks.length > 256) chunks = chunks.slice(-128);
          }
        }
      } catch (e) {
        if (opened) onLog(`rx err (${e?.name || 'Error'}): ${e?.message || e}`);
        if (!RECOVERABLE_READ.has(e?.name)) break;
      } finally {
        reader.releaseLock();
        if (realReader === reader) realReader = null;
      }
      if (ended) break;
    }
    if (outCtrl) {
      try { outCtrl.close(); } catch { /* ignore */ }
      outCtrl = null;
      outStream = null;
    }
  }

  return {
    getInfo() { return port.getInfo ? port.getInfo() : {}; },
    get writable() { return port.writable; },
    get readable() {
      if (!opened) return null;
      if (!outStream) {
        outStream = new ReadableStream({
          start(ctrl) {
            outCtrl = ctrl;
            for (const c of chunks) ctrl.enqueue(c);
            chunks = [];
          },
          cancel() {
            outCtrl = null;
            outStream = null;
          },
        });
      }
      return outStream;
    },
    async open(opts) {
      rxTotal = 0;
      chunks = [];
      outStream = null;
      outCtrl = null;
      const clean = { baudRate: opts?.baudRate || 115200, bufferSize: opts?.bufferSize || 8192 };
      for (const k of ['dataBits', 'stopBits', 'parity', 'flowControl']) {
        if (opts?.[k] !== undefined) clean[k] = opts[k];
      }
      await port.open(clean);
      opened = true;
      pumpDone = pump();
    },
    async close() {
      opened = false;
      if (outCtrl) {
        try { outCtrl.close(); } catch { /* ignore */ }
        outCtrl = null;
        outStream = null;
      }
      try { await realReader?.cancel(); } catch { /* ignore */ }
      try { await pumpDone; } catch { /* ignore */ }
      if (rxTotal) onLog(`rx bytes in session: ${rxTotal}`);
      try { if (port.readable || port.writable) await port.close(); } catch { /* ignore */ }
    },
    async setSignals(sig) {
      const clean = {};
      for (const k of ['dataTerminalReady', 'requestToSend', 'break']) {
        if (sig?.[k] !== undefined) clean[k] = sig[k];
      }
      return port.setSignals(clean);
    },
    async getSignals() {
      return port.getSignals ? port.getSignals() : {};
    },
  };
}

export async function flashBoard({ includeWeights, dioMode, skipReset, beforeOpen, onStatus, onProgress, onLog }) {
  // 1. Ask for the serial port immediately while the user click gesture is active (Firefox enforces
  //    strict user-activation rules and rejects requestPort() after unrelated awaits).
  let port;
  try {
    port = await navigator.serial.requestPort();
  } catch (e) {
    if (e?.name === 'NotFoundError') return { cancelled: true };
    throw new Error('Serial port selection blocked: ' + (e?.message || e));
  }
  // 2. Close any active UCI session before esptool-js opens the port.
  if (beforeOpen) await beforeOpen();
  try {
    const info = port.getInfo?.() || {};
    onLog(`port info: vid=${info.usbVendorId ?? '?'} pid=${info.usbProductId ?? '?'}`);
  } catch { /* ignore */ }

  onStatus('Loading flasher...');
  onProgress(0);

  const [{ ESPLoader, Transport }, manifestRes] = await Promise.all([
    loadEsptool(),
    fetch('firmware/manifest.json', { cache: 'no-cache' }),
  ]);
  if (!manifestRes.ok) throw new Error(`Cannot load firmware/manifest.json (HTTP ${manifestRes.status})`);
  const manifest = await manifestRes.json();

  let lineBuf = '';
  const flushBuf = () => { if (lineBuf.trim()) { onLog(lineBuf.trim()); lineBuf = ''; } };
  const terminal = {
    clean() {},
    writeLine(data) { flushBuf(); onLog(String(data)); },
    write(data) {
      lineBuf += String(data);
      const parts = lineBuf.split(/\r?\n/);
      lineBuf = parts.pop();
      for (const p of parts) if (p.trim()) onLog(p);
    },
  };

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const ch340Reset = (t) => ({
    async reset() {
      await t.setDTR(false);
      await t.setRTS(true);
      await sleep(150);
      await t.setDTR(true);
      await t.setRTS(false);
      await sleep(100);
      await t.setDTR(false);
    },
  });

  const wrapped = wrapPort(port, onLog);
  let transport = null;
  let esploader = null;
  const connectMode = async (mode, extra = {}) => {
    transport = new Transport(wrapped, false);
    esploader = new ESPLoader({
      transport,
      baudrate: 460800,
      romBaudrate: 115200,
      terminal,
      ...extra,
    });
    return await esploader.main(mode);
  };

  let chipName;
  let usedReset = false;
  try {
    if (skipReset) {
      onStatus('Connecting to bootloader (no reset)...');
      chipName = await connectMode('no_reset');
    } else {
      onStatus('Connecting to board...');
      try {
        chipName = await connectMode('default_reset');
        usedReset = true;
      } catch (e1) {
        flushBuf();
        onLog('default_reset failed (' + (e1?.message || e1) + '), trying CH340 reset...');
        try { await transport?.disconnect(); } catch { /* ignore */ }
        onStatus('Retrying with CH340 reset timing...');
        try {
          chipName = await connectMode('default_reset', {
            resetConstructors: { classicReset: ch340Reset },
          });
          usedReset = true;
        } catch (e2) {
          flushBuf();
          onLog('CH340 reset failed (' + (e2?.message || e2) + '), trying no_reset...');
          try { await transport?.disconnect(); } catch { /* ignore */ }
          onStatus('Retrying without auto-reset...');
          try {
            chipName = await connectMode('no_reset');
          } catch (e3) {
            flushBuf();
            const err = new Error(e1?.message || e3?.message || 'Failed to sync with bootloader');
            err.needsManualBoot = true;
            throw err;
          }
        }
      }
    }

    const key = chipKeyFromName(chipName);
    const cfg = key && manifest.chips?.[key];
    if (!cfg) throw new Error(`Unsupported chip "${chipName}". TinyPawn supports ESP8266 and ESP32-S3.`);

    const parts = includeWeights ? [...cfg.firmware, ...cfg.weights] : [...cfg.firmware];
    const fileArray = [];
    for (const part of parts) {
      onStatus(`Detected ${cfg.label} — downloading ${part.path}...`);
      const res = await fetch('firmware/' + part.path);
      if (!res.ok) throw new Error(`Cannot download ${part.path} (HTTP ${res.status})`);
      const data = new Uint8Array(await res.arrayBuffer());
      fileArray.push({ data, address: part.offset, name: part.path });
    }

    const sizes = fileArray.map((f) => f.data.length);
    const totalBytes = sizes.reduce((a, b) => a + b, 0);
    const prefix = sizes.map((_, i) => sizes.slice(0, i).reduce((a, b) => a + b, 0));

    onStatus(`Flashing ${cfg.label}...`);
    await esploader.writeFlash({
      fileArray: fileArray.map(({ data, address }) => ({ data, address })),
      flashSize: 'keep',
      flashMode: dioMode && key === 'ESP8266' ? 'dio' : 'keep',
      flashFreq: 'keep',
      eraseAll: false,
      compress: true,
      reportProgress(fileIndex, written, total) {
        const fileFrac = total ? Math.min(1, written / total) : 1;
        const done = prefix[fileIndex] + fileFrac * sizes[fileIndex];
        const pct = Math.min(100, Math.round((done / totalBytes) * 100));
        onProgress(pct);
        onStatus(`Flashing ${fileArray[fileIndex].name} (${pct} %)`);
      },
    });
    onProgress(100);

    let resetOk = false;
    if (usedReset) {
      onStatus('Restarting the board...');
      try {
        await esploader.after('hard_reset');
        resetOk = true;
      } catch (e) {
        onLog('post-flash reset skipped: ' + (e?.message || e));
      }
    }
    flushBuf();
    return { ok: true, label: cfg.label, chip: key, port, resetOk };
  } finally {
    flushBuf();
    try { await transport?.disconnect(); } catch { /* ignore */ }
    try { await wrapped.close(); } catch { /* ignore */ }
  }
}
