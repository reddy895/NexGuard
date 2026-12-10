'use strict';

const path = require('node:path');
require('dotenv').config({ path: path.resolve(__dirname, '..', '.env') });

const { loadConfig } = require('./config');

async function main() {
  const cfg = loadConfig();
  const url = `http://${cfg.host}:${cfg.port}/health`;
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(3000) });
    const data = await res.json();
    console.log(JSON.stringify(data, null, 2));
    process.exit(res.ok ? 0 : 1);
  } catch (err) {
    console.log(
      JSON.stringify(
        {
          status: 'unreachable',
          url,
          error: err.message,
          hint: 'Start Terminal 1 with: npm run backend',
        },
        null,
        2
      )
    );
    process.exit(1);
  }
}

main();
