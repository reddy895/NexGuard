'use strict';

const path = require('node:path');
const fs = require('node:fs');

require('dotenv').config({ path: path.resolve(__dirname, '..', '..', '.env') });

const { loadConfig, validateConfig, ROOT } = require('./config');
const { WhatsAppClient } = require('./client');
const { DispatchLedger } = require('./dedup');
const { createServer } = require('./server');

async function main() {
  const config = loadConfig();
  const errors = validateConfig(config);
  if (errors.length) {
    throw new Error(`Invalid WhatsApp configuration:\n- ${errors.join('\n- ')}`);
  }
  fs.mkdirSync(config.sessionDir, { recursive: true });
  const client = new WhatsAppClient(config);
  const ledger = new DispatchLedger(path.join(config.sessionDir, 'dispatch_ledger.json'));
  ledger.prune();
  const app = createServer({ config, client, ledger });

  const server = await new Promise((resolve, reject) => {
    const instance = app.listen(config.port, config.host, () => resolve(instance));
    instance.on('error', reject);
  });
  console.log(`[whatsapp] listening on http://${config.host}:${config.port} (dry_run=${config.dryRun})`);

  await client.start();

  let shuttingDown = false;
  const shutdown = async (signal) => {
    if (shuttingDown) return;
    shuttingDown = true;
    console.log(`[whatsapp] ${signal} received, shutting down`);
    server.close();
    await client.stop();
    process.exit(0);
  };
  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));
}

if (require.main === module) {
  main().catch((error) => {
    console.error(`[whatsapp] fatal: ${error.message}`);
    process.exit(1);
  });
}

module.exports = { main, ROOT };
