const mineflayer = require('mineflayer');

const bot = mineflayer.createBot({
  host: '127.0.0.1',
  port: 25565,
  username: 'RLSteveBot',
  version: '1.21.4', // try to pin; remove if unsupported
});

bot.once('spawn', () => {
  const p = bot.entity.position;
  console.log('[BOT] spawned at', p.x.toFixed(1), p.y.toFixed(1), p.z.toFixed(1));
  const items = bot.inventory.items().map(i => i.name + ' x' + i.count);
  console.log('[BOT] inventory:', items.join(', ') || '(empty)');
  console.log('[BOT] game.version =', bot.version);
  setTimeout(() => { console.log('[BOT] done'); process.exit(0); }, 4000);
});

bot.on('error', e => { console.error('[ERR]', e.message); process.exit(1); });
bot.on('kicked', r => { console.error('[KICKED]', r); process.exit(1); });
bot.on('end', () => console.log('[END]'));

setTimeout(() => { console.error('[TIMEOUT] no spawn'); process.exit(1); }, 15000);