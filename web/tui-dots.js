/**
 * lzllm TUI 2D Dot Matrix Visualizer
 * -----------------------------------
 * Renders authentic CLI / TUI 2D dot animations in pure Unicode monospace text (<pre>):
 *  1. 'flow-grid' — Rigid uniform BF16 lattice -> [ lzllm ] -> dense tiled crystal lattice
 *  2. 'flow-bits' — Bit-width stream: 16-dot BF16 (1+8+7) -> [ lzllm ] -> 12/11-dot lossless
 *  3. 'braille'   — High-res 2x4 Unicode Braille sub-pixel dot folding (U+2800..U+28FF)
 *  4. 'glyph'     — Discrete monospace quantum glyphs (· ∘ • ◉ ✦) in 2D tile rows
 *  5. 'inline'    — Compact Rust-TUI style inline compression & decode dot strip
 */

(() => {
  'use strict';

  const REDUCED_MOTION = window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Braille bit mapping inside a 2-col x 4-row cell:
  // (0,0)=0x01  (1,0)=0x08
  // (0,1)=0x02  (1,1)=0x10
  // (0,2)=0x04  (1,2)=0x20
  // (0,3)=0x40  (1,3)=0x80
  const BRAILLE_BITS = [
    [0x01, 0x08],
    [0x02, 0x10],
    [0x04, 0x20],
    [0x40, 0x80],
  ];

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  class TuiDotEngine {
    constructor(preEl, ui = {}) {
      this.pre = preEl;
      this.ui = ui;
      this.pattern = 'braille'; // 'braille' | 'glyph' | 'flow-grid' | 'flow-bits' | 'inline'
      this.palette = 'quantum'; // 'quantum' | 'mono' | 'phosphor'
      this.policy = 'zn4';      // 'zn4' | 'eh'
      this.autoPlay = !REDUCED_MOTION;
      this.manualComp = null;
      this.phaseTime = 0.06;
      this.cycleDuration = 12.0;
      this.visible = true;
      this.lastTs = 0;
      this.lastPlainText = '';

      this._initFlowGrid();
      this._initBrailleDots();
      this._initGlyphDots();
      this._observeVisibility();
      this._raf = requestAnimationFrame((ts) => this._loop(ts));
    }

    _initFlowGrid() {
      // Left 30 Braille cols (60x72 sub-px) + Center 14 ASCII cols ([ lzllm ]) + Right 30 Braille cols (60x72 sub-px)
      this.fSideCols = 30;
      this.fRows = 18;
      this.fSideW = this.fSideCols * 2; // 60 sub-px per side
      this.fH = this.fRows * 4;         // 72 sub-px tall

      // Deterministic role matrix for rigid 16-row tensor columns (32 repeating columns)
      const rand = mulberry32(314159);
      this.gridRoles = [];
      for (let c = 0; c < 64; c++) {
        const col = [];
        for (let r = 0; r < 16; r++) {
          const v = rand();
          col.push({
            role: v > 0.945 ? 'escape' : v > 0.50 ? 'exp' : 'sm',
            phase: rand() * Math.PI * 2,
          });
        }
        this.gridRoles.push(col);
      }
    }

    _initBrailleDots() {
      // Grid: 72 cols x 18 rows -> 144 x 72 Braille sub-pixels!
      this.bCols = 72;
      this.bRows = 18;
      this.bW = this.bCols * 2; // 144
      this.bH = this.bRows * 4; // 72

      const rand = mulberry32(202612);
      this.bDots = [];
      // 32 x 16 = 512 discrete quantum dots — exact integer grid coordinates (zero wobble/wave)
      const gx = 32;
      const gy = 16;
      for (let iy = 0; iy < gy; iy++) {
        for (let ix = 0; ix < gx; ix++) {
          const u = ix / (gx - 1);
          const v = iy / (gy - 1);

          // Uncompressed Full BF16: strictly aligned exact integer lattice
          // X: 10, 14, 18, ..., 134 (pitch = 4 sub-px = 2 Braille cells)
          // Y:  6, 10, 14, ...,  66 (pitch = 4 sub-px = 1 Braille row)
          const ex = 10 + ix * 4;
          const ey = 6 + iy * 4;

          // Compressed ZN4-RS: exact integer 2x2 tiled lattice (zero collisions, 100% conserved)
          const tileGapX = ix >= 16 ? 4 : 0;
          const tileGapY = iy >= 8 ? 2 : 0;
          const cxZn4 = 38 + ix * 2 + tileGapX; // 38..104
          const cyZn4 = 12 + iy * 3 + tileGapY; // 12..59

          // Compressed EH v2: ultra-dense exact integer entropy-coded block (pitch = 2x2)
          const cxEh = 41 + ix * 2; // 41..103
          const cyEh = 21 + iy * 2; // 21..51

          const r = rand();
          const role = r > 0.945 ? 'escape' : r > 0.52 ? 'exp' : 'sm';
          this.bDots.push({
            ix, iy, u, v,
            ex, ey,
            cxZn4, cyZn4,
            cxEh, cyEh,
            role,
            delay: u * 0.28 + Math.abs(v - 0.5) * 0.14,
            phase: rand() * Math.PI * 2,
          });
        }
      }
    }

    _initGlyphDots() {
      // Discrete character grid: 68 cols x 16 rows (literally 16 rows like ZN4 tile height!)
      this.gCols = 68;
      this.gRows = 16;
      const rand = mulberry32(7711);
      this.gCells = [];
      for (let r = 0; r < this.gRows; r++) {
        const row = [];
        for (let c = 0; c < 48; c++) {
          const roll = rand();
          const role = roll > 0.94 ? 'escape' : roll > 0.5 ? 'exp' : 'sm';
          row.push({ c, r, role, phase: rand() * Math.PI * 2 });
        }
        this.gCells.push(row);
      }
    }

    _observeVisibility() {
      if (!('IntersectionObserver' in window)) return;
      const obs = new IntersectionObserver((entries) => {
        this.visible = entries[0]?.isIntersecting ?? true;
      }, { threshold: 0.05 });
      obs.observe(this.pre);
    }

    setPattern(p) {
      if (p === 'flow-grid' || p === 'flow-bits' || p === 'braille' || p === 'glyph' || p === 'inline') {
        this.pattern = p;
      }
    }

    setPalette(pal) {
      this.palette = pal;
      this.pre.dataset.palette = pal;
    }

    setPolicy(pol) {
      this.policy = pol === 'eh' ? 'eh' : 'zn4';
    }

    setAutoPlay(flag) {
      this.autoPlay = !!flag;
      if (this.autoPlay) this.manualComp = null;
    }

    setManualCompression(v) {
      this.autoPlay = false;
      this.manualComp = clamp(v, 0, 1);
    }

    getPlainText() {
      return this.lastPlainText;
    }

    _computePhase(t) {
      if (this.manualComp !== null) {
        const c = this.manualComp;
        const stage = c < 0.12 ? 'full' : c > 0.88 ? 'infer' : 'fold';
        return {
          comp: c,
          stage,
          scan: c > 0.88 ? ((performance.now() * 0.0011) % 1.2) - 0.1 : -1,
          verify: -1,
        };
      }
      if (t < 0.18) return { comp: 0, stage: 'full', scan: -1, verify: -1 };
      if (t < 0.44) return { comp: (t - 0.18) / 0.26, stage: 'fold', scan: -1, verify: -1 };
      if (t < 0.74) {
        const p = (t - 0.44) / 0.30;
        return { comp: 1, stage: 'infer', scan: ((p * 2.0) % 1.15) - 0.08, verify: -1 };
      }
      if (t < 0.90) return { comp: 1 - (t - 0.74) / 0.16, stage: 'verify', scan: -1, verify: -1 };
      return { comp: 0, stage: 'verify', scan: -1, verify: (t - 0.90) / 0.10 };
    }

    _assembleFlowFrame(leftMasks, leftRoles, rightMasks, rightRoles, topLabel, bottomLabel, curRatio, useEh, timeSec) {
      const sideCols = this.fSideCols;
      const rows = this.fRows;

      // Center 14-character fixed-width [ lzllm ] module (strictly 1-cell narrow ASCII chars)
      const pulseOn = Math.sin(timeSec * 5.0) > 0;
      const csrSpark = pulseOn ? '*' : '.';
      const arrow = pulseOn ? '>' : '-';
      const polLabel = useEh ? '  EH v2   ' : '  ZN4-RS  ';
      const ratioLabel = ` ${curRatio.toFixed(2)}x    `;

      const centerRows = Array(rows).fill('              ');
      centerRows[2]  = '  .- CSR --.  ';
      centerRows[3]  = ` /   ${csrSpark} 0%   \\ `;
      centerRows[6]  = ' +----------+ ';
      centerRows[7]  = ' |  lzllm   | ';
      centerRows[8]  = `${arrow}|${polLabel}|${arrow}`;
      centerRows[9]  = `${arrow}|${ratioLabel}|${arrow}`;
      centerRows[10] = ' | BITEXACT | ';
      centerRows[11] = ' +----------+ ';

      const centerClass = (r) => {
        if (r === 2 || r === 3) return 'tui-violet';
        if (r === 7) return 'tui-star';
        if (r === 6 || r === 8 || r === 9 || r === 10 || r === 11) return 'tui-cyan';
        return 'tui-dim';
      };

      const roleClass = ['', 'tui-frame', 'tui-violet', 'tui-cyan', 'tui-star'];
      const renderSide = (masks, roles, r) => {
        let html = '';
        let plain = '';
        let curCls = '';
        let buf = '';
        const flush = () => {
          if (!buf) return;
          html += curCls ? `<span class="${curCls}">${buf}</span>` : buf;
          buf = '';
        };
        for (let c = 0; c < sideCols; c++) {
          const idx = r * sideCols + c;
          const m = masks[idx];
          const ch = String.fromCharCode(0x2800 + m);
          const cls = m === 0 ? '' : roleClass[roles[idx]];
          plain += ch;
          if (cls !== curCls) {
            flush();
            curCls = cls;
          }
          buf += ch;
        }
        flush();
        return { html, plain };
      };

      const rule = '─'.repeat(74);
      const htmlLines = [
        `<span class="tui-cyan">${escapeHtml(topLabel)}</span>`,
        `<span class="tui-dim">${rule}</span>`,
      ];
      const plainLines = [topLabel, rule];

      for (let r = 0; r < rows; r++) {
        const L = renderSide(leftMasks, leftRoles, r);
        const R = renderSide(rightMasks, rightRoles, r);
        const C = centerRows[r];
        const cCls = centerClass(r);
        htmlLines.push(`${L.html}<span class="${cCls}">${escapeHtml(C)}</span>${R.html}`);
        plainLines.push(`${L.plain}${C}${R.plain}`);
      }

      htmlLines.push(`<span class="tui-dim">${rule}</span>`);
      htmlLines.push(`<span class="tui-dim">${escapeHtml(bottomLabel)}</span>`);
      plainLines.push(rule, bottomLabel);

      this.lastPlainText = plainLines.join('\n');
      return htmlLines.join('\n');
    }

    _renderFlowGrid(state, timeSec) {
      // PATTERN 1: Rigid Uniform BF16 Tensor Lattice -> [ lzllm ] -> Hyper-Dense Tiled Lattice
      const sideCols = this.fSideCols;
      const rows = this.fRows;
      const sideW = this.fSideW; // 60 sub-px
      const H = this.fH;         // 72 sub-px
      const useEh = this.policy === 'eh';

      const compIntensity = this.manualComp !== null ? easeInOutCubic(this.manualComp) : 1.0;
      const targetRatio = useEh ? 1.432 : 1.299;
      const curRatio = lerp(1.0, targetRatio, compIntensity);
      const curGiB = lerp(16.6, useEh ? 13.1 : 14.2, compIntensity);

      const leftHalfH = H * 0.42; // 16 rows spaced cleanly across ~60 sub-px
      const rightHalfH = lerp(leftHalfH, H * (useEh ? 0.21 : 0.26), compIntensity);
      const midY = H * 0.53;

      const leftMasks = new Uint8Array(sideCols * rows);
      const leftRoles = new Uint8Array(sideCols * rows);
      const rightMasks = new Uint8Array(sideCols * rows);
      const rightRoles = new Uint8Array(sideCols * rows);

      const plot = (masks, roles, px, py, prio) => {
        const x = Math.round(px);
        const y = Math.round(py);
        if (x < 0 || x >= sideW || y < 0 || y >= H) return;
        const idx = (y >> 2) * sideCols + (x >> 1);
        masks[idx] |= BRAILLE_BITS[y & 3][x & 1];
        if (prio > roles[idx]) roles[idx] = prio;
      };

      // Clean bounding envelope showing rigid uncompressed height vs compressed height
      for (let x = 0; x < sideW; x += 2) {
        const u = x / (sideW - 1);
        const funnel = u > 0.72 ? easeInOutCubic((u - 0.72) / 0.28) : 0;
        const lh = lerp(leftHalfH + 2, rightHalfH + 2, funnel);
        plot(leftMasks, leftRoles, x, midY - lh, 1);
        plot(leftMasks, leftRoles, x, midY + lh, 1);

        plot(rightMasks, rightRoles, x, midY - (rightHalfH + 2), 1);
        plot(rightMasks, rightRoles, x, midY + (rightHalfH + 2), 1);
      }

      // Uniform conveyor advance in logical column units (NO random velocity per dot!)
      const colSpeed = REDUCED_MOTION ? 0 : (this.autoPlay ? 2.8 : 0.8);
      const colShift = timeSec * colSpeed;

      // LEFT: Spacious, strictly aligned uniform matrix (pitch = 6.0 sub-px)
      const leftPitch = 6.0;
      const leftFrac = colShift % 1.0;
      const leftBaseCol = Math.floor(colShift);

      for (let ci = -1; ci <= 11; ci++) {
        const x = (ci + leftFrac) * leftPitch;
        if (x < 0 || x >= sideW) continue;
        const logicalCol = (((leftBaseCol - ci) % 64) + 64) % 64;
        const colData = this.gridRoles[logicalCol];
        const u = x / (sideW - 1);
        const funnel = u > 0.72 ? easeInOutCubic((u - 0.72) / 0.28) : 0;
        const curHalfH = lerp(leftHalfH, rightHalfH, funnel);

        for (let r = 0; r < 16; r++) {
          const cell = colData[r];
          const laneSigned = (r / 15) * 2 - 1;
          let y = midY + laneSigned * curHalfH;

          // Outliers cleanly detach near lzllm entrance into the upper CSR bypass arc
          if (cell.role === 'escape' && u > 0.65) {
            const eu = easeInOutCubic((u - 0.65) / 0.35);
            y = lerp(y, 13, eu);
          }

          // Quantum shimmer: subtle brightness pulse on grid point (position stays strictly ordered!)
          const shimmer = Math.sin(timeSec * 2.6 + cell.phase) > 0.72;
          const prio = cell.role === 'escape' ? 4 : cell.role === 'sm' ? (shimmer ? 4 : 3) : 2;
          plot(leftMasks, leftRoles, x, y, prio);
          if (cell.role === 'escape') plot(leftMasks, leftRoles, x + 1, y, 4);
        }
      }

      // RIGHT: Strictly aligned HIGH-DENSITY compressed crystal tiles (pitch = 3.2..2.6 sub-px)
      // Same logical columns emerge at the exact same rate, packed tighter in both X and Y!
      const rightPitch = lerp(leftPitch, useEh ? 2.6 : 3.2, compIntensity);
      const rightFrac = colShift % 1.0;
      const rightBaseCol = Math.floor(colShift);
      const maxCols = Math.ceil(sideW / rightPitch) + 2;

      for (let ci = -1; ci <= maxCols; ci++) {
        const logicalIdx = rightBaseCol - ci;
        // Subtle 1.5 sub-px gap every 8 columns to visualize 16x256 tile blocks (layout: t16)
        const tileBreak = Math.floor(ci / 8) * (compIntensity * 1.4);
        const x = (ci + rightFrac) * rightPitch + tileBreak;
        if (x < 0 || x >= sideW) continue;

        const logicalCol = (((logicalIdx - 11) % 64) + 64) % 64;
        const colData = this.gridRoles[logicalCol];
        const u = x / (sideW - 1);

        for (let r = 0; r < 16; r++) {
          const cell = colData[r];
          const laneSigned = (r / 15) * 2 - 1;
          let y = midY + laneSigned * rightHalfH;

          // CSR escape dots descend smoothly from upper bypass back into their exact row slot
          if (cell.role === 'escape' && u < 0.28) {
            const eu = easeInOutCubic(u / 0.28);
            y = lerp(13, y, eu);
          }

          const prio = cell.role === 'escape' ? 4 : cell.role === 'sm' ? 3 : 2;
          plot(rightMasks, rightRoles, x, y, prio);
          if (cell.role === 'escape') plot(rightMasks, rightRoles, x + 1, y, 4);
        }
      }

      const topLabel = `  BF16 規則行列 (非圧縮 · 16.6 GiB) ──▶  [ lzllm ]  ──▶ 密格子タイル (${curGiB.toFixed(1)} GiB · ${curRatio.toFixed(2)}×)`;
      const bottomLabel = `  GRID CONVEYOR: 16行×等間隔行列 ──▶ lzllm (${useEh ? 'EH v2' : 'ZN4-RS'}) ──▶ 高密度16行タイル · 全ドット保持`;
      return this._assembleFlowFrame(leftMasks, leftRoles, rightMasks, rightRoles, topLabel, bottomLabel, curRatio, useEh, timeSec);
    }

    _renderFlowBits(state, timeSec) {
      // PATTERN 2: Bit-Width Contraction Stream
      // Left:  16-dot fixed BF16 weights [1 white sign + 8 violet exp + 7 cyan mantissa]
      // Right: 12-dot ZN4-RS [1+4+7] or 11-dot EH v2 [1+3+7] — mantissa untouched, exponent compressed!
      const sideCols = this.fSideCols;
      const rows = this.fRows;
      const sideW = this.fSideW; // 60 sub-px
      const H = this.fH;         // 72 sub-px
      const useEh = this.policy === 'eh';

      const compIntensity = this.manualComp !== null ? easeInOutCubic(this.manualComp) : 1.0;
      const targetRatio = useEh ? 1.432 : 1.299;
      const curRatio = lerp(1.0, targetRatio, compIntensity);
      const curGiB = lerp(16.6, useEh ? 13.1 : 14.2, compIntensity);

      const leftMasks = new Uint8Array(sideCols * rows);
      const leftRoles = new Uint8Array(sideCols * rows);
      const rightMasks = new Uint8Array(sideCols * rows);
      const rightRoles = new Uint8Array(sideCols * rows);

      const plot = (masks, roles, px, py, prio) => {
        const x = Math.round(px);
        const y = Math.round(py);
        if (x < 0 || x >= sideW || y < 0 || y >= H) return;
        const idx = (y >> 2) * sideCols + (x >> 1);
        masks[idx] |= BRAILLE_BITS[y & 3][x & 1];
        if (prio > roles[idx]) roles[idx] = prio;
      };

      // 11 clean horizontal weight lanes (spaced every 5 sub-px, centered in the 72-px frame)
      const laneCount = 11;
      const topY = 18;
      const laneStep = 4.6;

      // Subtle guide rails framing the bit-stream tracks
      for (let x = 0; x < sideW; x += 3) {
        plot(leftMasks, leftRoles, x, topY - 4, 1);
        plot(leftMasks, leftRoles, x, topY + (laneCount - 1) * laneStep + 4, 1);
        plot(rightMasks, rightRoles, x, topY - 4, 1);
        plot(rightMasks, rightRoles, x, topY + (laneCount - 1) * laneStep + 4, 1);
      }

      const speed = REDUCED_MOTION ? 0 : (this.autoPlay ? 1.15 : 0.35);
      const shiftUnits = timeSec * speed; // weights per second

      // LEFT: 16-dot BF16 weight packets (1 sign + 8 exp + 7 mantissa) + 3-dot separator = 19 sub-px stride
      const leftBits = 16;
      const leftStride = 19;
      const expBitsRight = Math.round(lerp(8, useEh ? 3 : 4, compIntensity));
      const rightBits = 1 + expBitsRight + 7; // 12 (ZN4-RS) or 11 (EH v2)
      const rightStride = rightBits + 2;      // 14 or 13 sub-px stride -> visibly 4+ weights fit where 3 fit on left!

      for (let lane = 0; lane < laneCount; lane++) {
        const y = topY + lane * laneStep;
        const lanePhase = (lane % 3) * 0.16; // slight clean stagger across rows
        const wShift = shiftUnits + lanePhase;

        // Draw Left uncompressed 16-bit weights
        const lBase = Math.floor(wShift);
        const lFrac = wShift % 1.0;
        for (let wi = -1; wi <= 4; wi++) {
          const startX = (wi + lFrac) * leftStride;
          const isEscape = (((lBase - wi) * 7 + lane * 13) & 31) === 0;

          for (let b = 0; b < leftBits; b++) {
            const x = startX + b;
            if (x < 0 || x >= sideW) continue;
            // Bit layout: [0]=Sign(star), [1..8]=Exponent(violet), [9..15]=Mantissa(cyan)
            const prio = b === 0 ? 4 : b <= 8 ? 2 : 3;
            plot(leftMasks, leftRoles, x, y, prio);
            // Make exponent & mantissa crisp 2px tall micro-bars on alternating rows? 1px-2px gives super crisp bar look
            if (b === 0 || (isEscape && b <= 8)) {
              plot(leftMasks, leftRoles, x, y - 1, isEscape ? 4 : 4);
            }
          }
          // If an outlier weight nears lzllm, send its CSR escape dot upward to the bypass arc
          if (isEscape && startX > sideW - 22 && startX < sideW) {
            const eu = easeInOutCubic((startX - (sideW - 22)) / 22);
            plot(leftMasks, leftRoles, startX + 4, lerp(y, 12, eu), 4);
            plot(leftMasks, leftRoles, startX + 5, lerp(y, 12, eu), 4);
          }
        }

        // Draw Right compressed lossless weights (shorter exponent, identical 7-dot cyan mantissa!)
        const rBase = Math.floor(wShift);
        const rFrac = wShift % 1.0;
        for (let wi = -1; wi <= 5; wi++) {
          const startX = (wi + rFrac) * rightStride;
          const isEscape = (((rBase - wi - 3) * 7 + lane * 13) & 31) === 0;

          for (let b = 0; b < rightBits; b++) {
            const x = startX + b;
            if (x < 0 || x >= sideW) continue;
            // Bit layout: [0]=Sign(star), [1..expBitsRight]=Compressed Exp(violet), [rest]=Exact 7-dot Mantissa(cyan)
            const prio = b === 0 ? 4 : b <= expBitsRight ? 2 : 3;
            plot(rightMasks, rightRoles, x, y, prio);
            if (b === 0) {
              plot(rightMasks, rightRoles, x, y - 1, 4);
            }
          }
          // Escape dot descends from CSR bypass back onto its weight on the right
          if (isEscape && startX >= 0 && startX < 20) {
            const eu = easeInOutCubic(startX / 20);
            plot(rightMasks, rightRoles, startX + 2, lerp(12, y, eu), 4);
            plot(rightMasks, rightRoles, startX + 3, lerp(12, y, eu), 4);
          }
        }
      }

      const topLabel = `  16-DOT BF16 [白1+紫8+青7]   ──▶  [ lzllm ]  ──▶ ${rightBits}-DOT [白1+紫${expBitsRight}+青7] (${curGiB.toFixed(1)} GiB)`;
      const bottomLabel = `  BIT-WIDTH STREAM: 紫(指数8b→${expBitsRight}b)だけ収縮 · 青(仮数7b)完全不変 · 外れ値はCSR無欠損`;
      return this._assembleFlowFrame(leftMasks, leftRoles, rightMasks, rightRoles, topLabel, bottomLabel, curRatio, useEh, timeSec);
    }

    _renderBraille(state, timeSec) {
      const cols = this.bCols;
      const rows = this.bRows;
      const masks = new Uint8Array(cols * rows);
      // Role priority per cell: 0=empty, 1=frame, 2=exp(violet), 3=sm(cyan), 4=escape/beam(star)
      const roles = new Uint8Array(cols * rows);

      const setPixel = (px, py, rolePrio) => {
        const x = Math.round(px);
        const y = Math.round(py);
        if (x < 0 || x >= this.bW || y < 0 || y >= this.bH) return;
        const cx = x >> 1;
        const cy = y >> 2;
        const idx = cy * cols + cx;
        masks[idx] |= BRAILLE_BITS[y & 3][x & 1];
        if (rolePrio > roles[idx]) roles[idx] = rolePrio;
      };

      const cGlobal = easeInOutCubic(clamp(state.comp, 0, 1));
      const useEh = this.policy === 'eh';

      // Draw crisp symmetrical dotted bounding box snugly framing the exact integer lattice
      const bx0 = Math.round(lerp(6, useEh ? 37 : 34, cGlobal));
      const bx1 = Math.round(lerp(138, useEh ? 107 : 108, cGlobal));
      const by0 = Math.round(lerp(3, useEh ? 18 : 9, cGlobal));
      const by1 = Math.round(lerp(69, useEh ? 54 : 62, cGlobal));

      for (let x = bx0; x <= bx1; x += 2) {
        setPixel(x, by0, 1);
        setPixel(x, by1, 1);
      }
      for (let y = by0; y <= by1; y += 2) {
        setPixel(bx0, y, 1);
        setPixel(bx1, y, 1);
      }

      // Plot all 512 conserved quantum dots — strictly locked to integer lattice when uncompressed or compressed!
      for (let i = 0; i < this.bDots.length; i++) {
        const d = this.bDots[i];
        const local = easeInOutCubic(clamp((state.comp - d.delay * 0.35) / 0.65, 0, 1));
        const tx = useEh ? d.cxEh : d.cxZn4;
        const ty = useEh ? d.cyEh : d.cyZn4;
        const arc = Math.sin(local * Math.PI);

        // Zero jitter: exact integer grid in uncompressed (local=0) and compressed (local=1) states.
        // Only during mid-fold transit do CSR escape dots lift cleanly along an arc.
        const x = lerp(d.ex, tx, local);
        const y = lerp(d.ey, ty, local) - (d.role === 'escape' ? arc * 5.0 : 0);

        const shimmer = Math.sin(timeSec * 2.4 + d.phase) > 0.84;
        let prio = d.role === 'escape' ? 4 : d.role === 'sm' ? (shimmer ? 4 : 3) : 2;
        if (state.scan >= 0) {
          const scanX = bx0 + state.scan * (bx1 - bx0);
          if (Math.abs(x - scanX) < 5.0) prio = 4;
        }
        if (state.verify >= 0) {
          const vx = state.verify * this.bW;
          if (Math.abs(x - vx) < 6.5) prio = 4;
        }

        setPixel(x, y, prio);
        if (d.role === 'escape' && local > 0.05 && local < 0.95) {
          setPixel(x + 1, y, 4);
        }
      }

      // Build colored HTML + plain text lines
      const targetGiB = useEh ? 13.1 : 14.2;
      const curGiB = lerp(16.6, targetGiB, cGlobal).toFixed(1);
      const ratio = lerp(1.0, useEh ? 1.432 : 1.299, cGlobal).toFixed(2);
      const stageTag = {
        full: 'FULL BF16 MATRIX (32×16)',
        fold: useEh ? 'EH v2 FOLDING           ' : 'ZN4-RS FOLDING          ',
        infer: 'VRAM FUSED GEMV         ',
        verify: 'BIT-EXACT VERIFIED ✓    ',
      }[state.stage];

      const barLen = 20;
      const filled = Math.round(cGlobal * barLen);
      const bar = '━'.repeat(filled) + '─'.repeat(barLen - filled);

      const headerPlain = `▸ lzllm :: 2D BRAILLE QUANTUM MATRIX [${useEh ? 'EH v2' : 'ZN4-RS'}]   ${stageTag}`;
      const rulePlain = '─'.repeat(72);
      const footerPlain = `  DOTS 512/512 · ${curGiB} GiB (${ratio}×) · [${bar}] · Δ=0.000000`;

      const htmlLines = [
        `<span class="tui-cyan">${escapeHtml(headerPlain)}</span>`,
        `<span class="tui-dim">${rulePlain}</span>`,
      ];
      const plainLines = [headerPlain, rulePlain];

      const roleClass = ['', 'tui-frame', 'tui-violet', 'tui-cyan', 'tui-star'];

      for (let r = 0; r < rows; r++) {
        let htmlRow = '';
        let plainRow = '';
        let curCls = '';
        let buf = '';

        const flush = () => {
          if (!buf) return;
          htmlRow += curCls ? `<span class="${curCls}">${buf}</span>` : buf;
          buf = '';
        };

        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c;
          const m = masks[idx];
          // Use U+2800 (Braille Blank) for empty cells so every cell shares identical glyph width
          const ch = String.fromCharCode(0x2800 + m);
          const cls = m === 0 ? '' : roleClass[roles[idx]];
          plainRow += ch;
          if (cls !== curCls) {
            flush();
            curCls = cls;
          }
          buf += ch;
        }
        flush();
        htmlLines.push(htmlRow);
        plainLines.push(plainRow);
      }

      htmlLines.push(`<span class="tui-dim">${rulePlain}</span>`);
      htmlLines.push(`<span class="tui-dim">${escapeHtml(footerPlain)}</span>`);
      plainLines.push(rulePlain, footerPlain);

      this.lastPlainText = plainLines.join('\n');
      return htmlLines.join('\n');
    }

    _renderGlyph(state, timeSec) {
      const cGlobal = easeInOutCubic(clamp(state.comp, 0, 1));
      const useEh = this.policy === 'eh';
      const targetCols = useEh ? 32 : 36; // 48 -> 36 (1.33x) or 32 (1.50x)
      const activeWidth = Math.round(lerp(48, targetCols, cGlobal));
      const totalWidth = 48;

      const stageTag = {
        full: 'UNCOMPRESSED 16-bit',
        fold: 'PACKING 16-ROW TILE',
        infer: 'FUSED GEMV STREAM  ',
        verify: 'BIT-EXACT VERIFIED ',
      }[state.stage];

      const headerPlain = `▸ lzllm :: 2D GLYPH TILE MATRIX (layout: t16)   ${stageTag}`;
      const rulePlain = '─'.repeat(70);
      const htmlLines = [
        `<span class="tui-cyan">${escapeHtml(headerPlain)}</span>`,
        `<span class="tui-dim">${rulePlain}</span>`,
      ];
      const plainLines = [headerPlain, rulePlain];

      const scanCol = state.scan >= 0 ? Math.round(state.scan * activeWidth) : -1;

      for (let r = 0; r < this.gRows; r++) {
        const rowPrefix = `r${String(r).padStart(2, '0')} │ `;
        let htmlRow = `<span class="tui-dim">${rowPrefix}</span>`;
        let plainRow = rowPrefix;

        const rowDots = this.gCells[r];
        // Map all 48 logical dots into `activeWidth` columns so density visibly increases while keeping every row intact!
        for (let x = 0; x < totalWidth; x++) {
          if (x < activeWidth) {
            const srcIdx = Math.min(47, Math.floor((x / activeWidth) * 48));
            const dot = rowDots[srcIdx];
            const isScanned = scanCol >= 0 && Math.abs(x - scanCol) <= 1;
            const pulse = Math.sin(timeSec * 3.0 + dot.phase) > 0.35;

            let ch = '•';
            let cls = 'tui-cyan';

            if (isScanned) {
              ch = '✦';
              cls = 'tui-star';
            } else if (dot.role === 'escape') {
              ch = cGlobal > 0.5 ? '✦' : '◈';
              cls = 'tui-star';
            } else if (dot.role === 'exp') {
              ch = cGlobal > 0.55 ? '◉' : (pulse ? '•' : '∘');
              cls = 'tui-violet';
            } else {
              ch = cGlobal > 0.55 ? '●' : (pulse ? '•' : '·');
              cls = 'tui-cyan';
            }

            htmlRow += `<span class="${cls}">${ch}</span>`;
            plainRow += ch;
          } else {
            // Reclaimed VRAM space shown as subtle empty quantum grid
            const ch = (x === activeWidth && cGlobal > 0.15) ? '▏' : '·';
            const cls = (x === activeWidth && cGlobal > 0.15) ? 'tui-cyan' : 'tui-empty';
            htmlRow += `<span class="${cls}">${ch}</span>`;
            plainRow += ch;
          }
        }

        const savedPct = Math.round(((totalWidth - activeWidth) / totalWidth) * 100);
        const suffix = ` │ ${savedPct > 0 ? '-' + String(savedPct).padStart(2, ' ') + '% VRAM' : ' FULL  '}`;
        htmlRow += `<span class="tui-dim">${suffix}</span>`;
        plainRow += suffix;
        htmlLines.push(htmlRow);
        plainLines.push(plainRow);
      }

      const legendPlain = `  ●/• sm(8b)  ◉/∘ exp(${useEh ? 'Huffman' : '4b nib'})  ✦ CSR escape  · freed VRAM · 0 bits lost`;
      htmlLines.push(`<span class="tui-dim">${rulePlain}</span>`);
      htmlLines.push(`<span class="tui-dim">${escapeHtml(legendPlain)}</span>`);
      plainLines.push(rulePlain, legendPlain);

      this.lastPlainText = plainLines.join('\n');
      return htmlLines.join('\n');
    }

    _renderInline(state, timeSec) {
      // Directly inspired by lzllm's Rust inline TUI (compact 2D Braille sparkline + live status lines)
      const cGlobal = easeInOutCubic(clamp(state.comp, 0, 1));
      const useEh = this.policy === 'eh';
      const targetGiB = useEh ? 13.1 : 14.2;
      const curGiB = lerp(16.6, targetGiB, cGlobal).toFixed(2);
      const ratio = lerp(1.0, useEh ? 1.432 : 1.299, cGlobal).toFixed(3);
      const tokS = state.stage === 'infer' ? (useEh ? '17.0' : '57.9') : (useEh ? '16.8' : '48.6');

      // 64-col x 4-row mini Braille compression wave
      const cols = 64;
      const rows = 4;
      const W = cols * 2;
      const H = rows * 4;
      const masks = new Uint8Array(cols * rows);
      const roles = new Uint8Array(cols * rows);

      const plot = (x, y, prio) => {
        const ix = Math.round(x);
        const iy = Math.round(y);
        if (ix < 0 || ix >= W || iy < 0 || iy >= H) return;
        const idx = (iy >> 2) * cols + (ix >> 1);
        masks[idx] |= BRAILLE_BITS[iy & 3][ix & 1];
        if (prio > roles[idx]) roles[idx] = prio;
      };

      const activeW = lerp(W - 4, W * (useEh ? 0.62 : 0.72), cGlobal);
      for (let i = 0; i < 160; i++) {
        const u = i / 159;
        const x = 2 + u * activeW;
        const wave = Math.sin(u * 14 + timeSec * 2.8) * (H * 0.34) * (1 - cGlobal * 0.35);
        const y = H * 0.5 + wave;
        const prio = i % 17 === 0 ? 4 : i % 2 === 0 ? 3 : 2;
        plot(x, y, prio);
        if (cGlobal > 0.45) {
          plot(x, H * 0.5 - wave * 0.55, prio === 3 ? 2 : 3);
        }
      }

      const roleClass = ['', 'tui-frame', 'tui-violet', 'tui-cyan', 'tui-star'];
      const waveHtml = [];
      const wavePlain = [];
      for (let r = 0; r < rows; r++) {
        let hr = '  ';
        let pr = '  ';
        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c;
          const m = masks[idx];
          const ch = String.fromCharCode(0x2800 + m);
          pr += ch;
          hr += m === 0 ? ch : `<span class="${roleClass[roles[idx]]}">${ch}</span>`;
        }
        waveHtml.push(hr);
        wavePlain.push(pr);
      }

      const pct = Math.round(cGlobal * 100);
      const barW = 28;
      const doneW = Math.round(cGlobal * barW);
      const progressBar = '━'.repeat(doneW) + '─'.repeat(barW - doneW);

      const isEn = window.lzllmI18n && window.lzllmI18n.lang === 'en';
      const samplePrompt = isEn ? 'How tall is Mount Fuji?' : '富士山の高さは？';
      const lines = [
        {
          h: `<span class="tui-cyan">&gt;</span> /compress Qwen--Qwen3-8B <span class="tui-violet">${useEh ? 'capacity' : 'speed'}</span>`,
          p: `> /compress Qwen--Qwen3-8B ${useEh ? 'capacity' : 'speed'}`,
        },
        {
          h: `<span class="tui-dim">  [BF16 quantum field -> ${useEh ? 'EH v2 32-lane Huffman' : 'ZN4-RS 16x256 tiled'} · bit-exact lossless]</span>`,
          p: `  [BF16 quantum field -> ${useEh ? 'EH v2 32-lane Huffman' : 'ZN4-RS 16x256 tiled'} · bit-exact lossless]`,
        },
        ...waveHtml.map((h, i) => ({ h, p: wavePlain[i] })),
        {
          h: `  <span class="tui-cyan">${progressBar}</span>  <span class="tui-star">${String(pct).padStart(3, ' ')}%</span>  ${curGiB} / 16.60 GiB  <span class="tui-violet">${ratio}×</span>  <span class="tui-star">Δ=0.000000</span>`,
          p: `  ${progressBar}  ${String(pct).padStart(3, ' ')}%  ${curGiB} / 16.60 GiB  ${ratio}×  Δ=0.000000`,
        },
        {
          h: `<span class="tui-dim">──────────────────────────────────────────────────────────────────────</span>`,
          p: `──────────────────────────────────────────────────────────────────────`,
        },
        {
          h: `<span class="tui-cyan">&gt;</span> ${samplePrompt} <span class="tui-dim">▍</span>`,
          p: `> ${samplePrompt} ▍`,
        },
        {
          h: `<span class="tui-dim">Qwen--Qwen3-8B-${useEh ? 'capacity' : 'speed'} │ ctx 8192 │ cuda:0 │ bit-exact BF16 │ </span><span class="tui-cyan">${tokS} Tok/s</span>`,
          p: `Qwen--Qwen3-8B-${useEh ? 'capacity' : 'speed'} │ ctx 8192 │ cuda:0 │ bit-exact BF16 │ ${tokS} Tok/s`,
        },
      ];

      this.lastPlainText = lines.map((l) => l.p).join('\n');
      return lines.map((l) => l.h).join('\n');
    }

    _loop(ts) {
      this._raf = requestAnimationFrame((t) => this._loop(t));
      if (!this.visible) {
        this.lastTs = ts;
        return;
      }

      // Throttle to ~24fps for authentic crisp terminal feel & low CPU usage
      if (this.lastTs && ts - this.lastTs < 42) return;
      const dt = Math.min(0.08, this.lastTs ? (ts - this.lastTs) / 1000 : 0.042);
      this.lastTs = ts;

      if (this.autoPlay) {
        this.phaseTime = (this.phaseTime + dt / this.cycleDuration) % 1;
      }

      const state = this._computePhase(this.phaseTime);
      const timeSec = ts * 0.001;

      if (this.ui.sliderEl && this.manualComp === null) {
        this.ui.sliderEl.value = String(Math.round(easeInOutCubic(state.comp) * 100));
      }

      let html = '';
      if (this.pattern === 'flow-grid') html = this._renderFlowGrid(state, timeSec);
      else if (this.pattern === 'flow-bits') html = this._renderFlowBits(state, timeSec);
      else if (this.pattern === 'braille') html = this._renderBraille(state, timeSec);
      else if (this.pattern === 'glyph') html = this._renderGlyph(state, timeSec);
      else html = this._renderInline(state, timeSec);

      this.pre.innerHTML = html;
    }
  }

  window.addEventListener('DOMContentLoaded', () => {
    const pre = document.getElementById('tui-dot-screen');
    if (!pre) return;

    const slider = document.getElementById('tui-compression-slider');
    const playBtn = document.getElementById('tui-toggle-play');
    const copyBtn = document.getElementById('tui-copy-frame');

    const engine = new TuiDotEngine(pre, { sliderEl: slider });

    // Optional query parameter ?tui=flow-grid|flow-bits|braille|glyph|inline for direct linking
    const initPattern = new URLSearchParams(window.location.search).get('tui');
    if (initPattern) {
      engine.setPattern(initPattern);
      document.querySelectorAll('[data-tui-pattern]').forEach((b) => {
        b.classList.toggle('is-active', b.dataset.tuiPattern === initPattern);
      });
    }

    document.querySelectorAll('[data-tui-pattern]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-tui-pattern]').forEach((b) => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        engine.setPattern(btn.dataset.tuiPattern);
      });
    });

    document.querySelectorAll('[data-tui-palette]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-tui-palette]').forEach((b) => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        engine.setPalette(btn.dataset.tuiPalette);
      });
    });

    document.querySelectorAll('[data-tui-policy]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-tui-policy]').forEach((b) => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        engine.setPolicy(btn.dataset.tuiPolicy);
      });
    });

    const tr = (key, fallback) => (window.lzllmI18n ? window.lzllmI18n.t(key) : fallback);
    const syncPlayLabel = () => {
      if (!playBtn) return;
      playBtn.textContent = engine.autoPlay ? tr('tui_pause', '❚❚ 一時停止') : tr('tui_play', '▶ 自動再生');
    };

    if (slider) {
      slider.addEventListener('input', (e) => {
        engine.setManualCompression(Number(e.target.value) / 100);
        syncPlayLabel();
      });
    }

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        engine.setAutoPlay(!engine.autoPlay);
        syncPlayLabel();
      });
    }

    window.addEventListener('lzllm:langchange', () => {
      syncPlayLabel();
    });

    if (copyBtn) {
      copyBtn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(engine.getPlainText());
          const orig = copyBtn.textContent;
          copyBtn.textContent = tr('install_copied', 'コピー済み ✓');
          setTimeout(() => { copyBtn.textContent = orig; }, 1600);
        } catch {
          // ignore
        }
      });
    }

    // Install tab switcher (ROCm / CUDA / Rust CLI)
    const installCopyCommands = {
      rocm: 'uv sync --extra rocm && (cd rust && cargo build --release) && ./rust/target/release/lzllm selftest && ./rust/target/release/lzllm',
      cuda: 'uv sync --extra cuda && (cd rust && cargo build --release) && ./rust/target/release/lzllm selftest && ./rust/target/release/lzllm tune',
      rust: '.venv/bin/python -m lzllm.serve &',
    };
    let activeInstallTab = 'rocm';
    document.querySelectorAll('[data-install-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.installTab;
        activeInstallTab = target;
        document.querySelectorAll('[data-install-tab]').forEach((b) => {
          b.classList.toggle('is-active', b === btn);
        });
        document.querySelectorAll('[data-install-pane]').forEach((pane) => {
          pane.classList.toggle('is-active', pane.dataset.installPane === target);
        });
      });
    });

    const installCopyBtn = document.getElementById('install-copy-btn');
    if (installCopyBtn) {
      installCopyBtn.addEventListener('click', async () => {
        const cmd = installCopyCommands[activeInstallTab] || installCopyCommands.rocm;
        try {
          await navigator.clipboard.writeText(cmd);
          installCopyBtn.textContent = tr('install_copied', 'コピー済み ✓');
          setTimeout(() => { installCopyBtn.textContent = tr('install_copy', 'コピー'); }, 1500);
        } catch {
          // ignore
        }
      });
    }

    // Generic command copy buttons
    document.querySelectorAll('[data-copy]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(btn.dataset.copy);
          const orig = btn.textContent;
          btn.textContent = 'Copied ✓';
          setTimeout(() => { btn.textContent = orig; }, 1500);
        } catch {
          // ignore
        }
      });
    });
  });
})();
