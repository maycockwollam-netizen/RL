const mineflayer = require('mineflayer');
const { pathfinder, Movements, goals } = require('mineflayer-pathfinder');
const fs = require('fs');
const vec3 = require('vec3');

// ---------- load Q-table (dist-state brain) ----------
const q = new Map();
for (const line of fs.readFileSync('/workspace/skillenv/qweights.txt', 'utf8').split('\n')) {
  const parts = line.trim().split(/\s+/);
  if (!parts[0] || parts[0].startsWith('#')) continue;
  q.set(parseInt(parts[0]), parts.slice(1).map(Number));
}
console.log('[BOT] loaded Q states:', q.size);

const ARENA_R = 10;
const ACT_NAME = ['N', 'S', 'E', 'W', 'MINE', 'CRAFT'];
const MOVE_D = [[0, 1], [0, -1], [1, 0], [-1, 0]];

// ---------- bot ----------
const bot = mineflayer.createBot({ host: '127.0.0.1', port: 25565, username: 'RLSteveBot' });
bot.loadPlugin(pathfinder);
const mcData = require('minecraft-data')(bot.version);

// virtual inventory (mirrors the Java plugin semantics)
let V = { logs: 0, planks: 0, sticks: 0, table: 0 };

function LOG_NAMES() { return ['oak_log', 'spruce_log', 'birch_log', 'jungle_log', 'acacia_log', 'dark_oak_log', 'mangrove_log', 'cherry_log']; }

function nearestTree() {
  let best = null, bestD = Infinity;
  const pos = bot.entity.position;
  const bx = Math.floor(pos.x), bz = Math.floor(pos.z);
  for (let dx = -14; dx <= 14; dx++) {
    for (let dz = -14; dz <= 14; dz++) {
      const block = bot.blockAt(vec3(bx + dx, Math.floor(pos.y), bz + dz));
      if (block && LOG_NAMES().includes(block.name)) {
        const d = Math.max(Math.abs(bx + dx - bx), Math.abs(bz + dz - bz)); // == |dx|,|dz|
        if (Math.max(Math.abs(dx), Math.abs(dz)) < bestD) {
          bestD = Math.max(Math.abs(dx), Math.abs(dz));
          best = { x: bx + dx, z: bz + dz, dist: bestD };
        }
      }
    }
  }
  return best;
}

function distanceTier(d) {
  if (d === null || d < 0) return 2;
  if (d <= 1) return 0;
  if (d <= 4) return 1;
  return 2;
}

function stateIndex() {
  const l = Math.min(V.logs, 3);
  const p = Math.min(V.planks, 6);
  const s = Math.min(V.sticks, 4);
  const t = V.table ? 1 : 0;
  let dx = 0, dz = 0, d = 2;
  const tr = nearestTree();
  if (tr) {
    const bx = Math.floor(bot.entity.position.x);
    const bz = Math.floor(bot.entity.position.z);
    dx = Math.sign(tr.x - bx);
    dz = Math.sign(tr.z - bz);
    d = distanceTier(tr.dist);
  }
  return ((((((l * 7 + p) * 5 + s) * 2 + t) * 3 + d) * 3 + (dx + 1)) * 3 + (dz + 1));
}

function blockAtOffset(dx, dz) {
  const p = bot.entity.position;
  return bot.blockAt(vec3(Math.floor(p.x) + dx, Math.floor(p.y), Math.floor(p.z) + dz));
}

function validActions() {
  const m = [false, false, false, false, false, false];
  const bx = Math.floor(bot.entity.position.x);
  const bz = Math.floor(bot.entity.position.z);
  for (let a = 0; a < 4; a++) {
    const gx = bx + MOVE_D[a][0], gz = bz + MOVE_D[a][1];
    const inside = Math.abs(gx) <= ARENA_R && Math.abs(gz) <= ARENA_R;
    const b = bot.blockAt(vec3(gx, Math.floor(bot.entity.position.y), gz));
    const occupied = b && (LOG_NAMES().includes(b.name) || b.name === 'cobblestone');
    m[a] = inside && !occupied;
  }
  for (let dx = -1; dx <= 1; dx++) {
    for (let dz = -1; dz <= 1; dz++) {
      if (dx === 0 && dz === 0) continue;
      const b = blockAtOffset(dx, dz);
      if (b && LOG_NAMES().includes(b.name)) { m[4] = true; break; }
    }
    if (m[4]) break;
  }
  m[5] = (V.table === 1 && V.planks >= 3 && V.sticks >= 2) ||
         (V.table === 0 && V.planks >= 4) || (V.planks >= 2) || (V.logs >= 1);
  if (!m.some(Boolean)) m.fill(true);
  return m;
}

function chooseAction() {
  const idx = stateIndex();
  const row = q.get(idx);
  const valid = validActions();
  if (!row) {
    const opts = [];
    for (let a = 0; a < 6; a++) if (valid[a]) opts.push(a);
    return opts[Math.floor(Math.random() * opts.length)];
  }
  let best = -1, bv = -Infinity;
  for (let a = 0; a < 6; a++) if (valid[a] && row[a] > bv) { bv = row[a]; best = a; }
  if (best < 0) {
    const opts = [];
    for (let a = 0; a < 6; a++) if (valid[a]) opts.push(a);
    best = opts[Math.floor(Math.random() * opts.length)];
  }
  return best;
}

function craftOnce() {
  if (V.table === 1 && V.planks >= 3 && V.sticks >= 2) { V.planks -= 3; V.sticks -= 2; V.table = 2; return 'pickaxe'; }
  if (V.table === 0 && V.planks >= 4) { V.planks -= 4; V.table = 1; return 'table'; }
  if (V.planks >= 2) { V.planks -= 2; V.sticks += 4; return 'sticks'; }
  if (V.logs >= 1) { V.logs -= 1; V.planks += 4; return 'planks'; }
  return 'none';
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function moveToward(a) {
  // discrete one-cell step: look at target cell, hold forward until close
  const p0 = bot.entity.position;
  const bx = Math.floor(p0.x), bz = Math.floor(p0.z);
  const tx = bx + MOVE_D[a][0], tz = bz + MOVE_D[a][1];
  try {
    await bot.lookAt(vec3(tx + 0.5, p0.y, tz + 0.5), false, false);
  } catch (e) { return; }
  bot.setControlState('forward', true);
  for (let i = 0; i < 10; i++) {
    await sleep(120);
    const p = bot.entity.position;
    if (Math.hypot(p.x - (tx + 0.5), p.z - (tz + 0.5)) < 0.45) break;
  }
  bot.setControlState('forward', false);
  await sleep(120);
}

async function mineAdjacent() {
  for (let dx = -1; dx <= 1; dx++) {
    for (let dz = -1; dz <= 1; dz++) {
      if (dx === 0 && dz === 0) continue;
      const b = blockAtOffset(dx, dz);
      if (b && LOG_NAMES().includes(b.name)) {
        try {
          await bot.dig(b);
          V.logs += 1;
          return true;
        } catch (e) {
          return false;
        }
      }
    }
  }
  return false;
}

function printMap() {
  const p = bot.entity.position;
  const bx = Math.floor(p.x), bz = Math.floor(p.z);
  const R = 11;
  let lines = [];
  for (let dz = -R; dz <= R; dz++) {
    let row = '';
    for (let dx = -R; dx <= R; dx++) {
      if (dx === 0 && dz === 0) { row += '@'; continue; }
      const b = bot.blockAt(vec3(bx + dx, Math.floor(p.y), bz + dz));
      if (b && LOG_NAMES().includes(b.name)) row += 'O';
      else if (b && b.name === 'cobblestone') row += '#';
      else row += '.';
    }
    lines.push(row);
  }
  console.log('[MAP] random map quanh spawn (@=bot, O=cây, #=đá):');
  lines.forEach(l => console.log('[MAP] ' + l));
}

let lastV = '';

async function runStep() {
  const a = chooseAction();
  if (a < 4) await moveToward(a);
  else if (a === 4) await mineAdjacent();
  else craftOnce();
  const vs = `l${V.logs}p${V.planks}s${V.sticks}t${V.table}`;
  if (vs !== lastV) {
    console.log(`[ĐB] ${ACT_NAME[a]} -> V(${vs})`);
    lastV = vs;
  }
  return a;
}

bot.once('spawn', async () => {
  console.log('[BOT] spawned at', bot.entity.position.x.toFixed(1), bot.entity.position.y.toFixed(1), bot.entity.position.z.toFixed(1));
  await sleep(2500); // let client chunks load before scanning
  printMap();
  const t0 = Date.now();
  for (let step = 0; step < 250; step++) {
    const a = await runStep();
    if (V.table === 2) {
      console.log(`[BOT] ✅ HOÀN THÀNH cuốc gỗ sau ${step + 1} bước (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
      process.exit(0);
    }
    if (step % 40 === 0) {
      const p = bot.entity.position;
      console.log(`[BOT] step=${step} pos=(${p.x.toFixed(1)},${p.z.toFixed(1)}) V(l${V.logs},p${V.planks},s${V.sticks},t${V.table}) act=${ACT_NAME[a]}`);
    }
    if (step === 249) console.log('[BOT] ✗ HẾT GIỜ (250 bước)');
  }
  process.exit(0);
});

bot.on('error', e => { console.error('[ERR]', e.message); process.exit(1); });
bot.on('kicked', r => { console.error('[KICKED]', r); process.exit(1); });
setTimeout(() => { console.error('[BOT] timeout'); process.exit(1); }, 90000);