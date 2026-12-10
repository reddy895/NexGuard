# NexGuard 2.0 — WhatsApp Service & Limitations

## Two-Terminal Startup

Terminal 1 launches the Node.js WhatsApp Web bridge:

```bash
npm run backend
```

On first run, `whatsapp-web.js` opens a headless Chromium/Chrome session via `LocalAuth` (`whatsapp_service/session/`) and prints a live terminal QR code. Scan it once using **WhatsApp → Linked Devices**. Subsequent restarts automatically restore the saved session.

## Safety Gate (Test vs Production Dispatch)

- `NEXGUARD_TEST_MODE=true`: Disables Puppeteer/Chrome and simulates dispatch for automated testing.
- `WHATSAPP_PRODUCTION_DISPATCH=false` (default in `.env.example`): Opens the real WhatsApp QR session and accepts IPC payloads, but logs a simulated dispatch rather than sending external messages.
- Live emergency alerts require **both** `WHATSAPP_PRODUCTION_DISPATCH=true` and a real numeric `WHATSAPP_TARGET` (e.g. `919876543210`).

## Localhost IPC Contract

- `GET http://127.0.0.1:8001/health` — Public readiness check (`whatsapp_state`, `ready`, `pending_incidents`).
- `GET http://127.0.0.1:8001/status` — Authenticated status (`X-API-Key`).
- `POST http://127.0.0.1:8001/dispatch` — Authenticated (`X-API-Key`), accepts multipart image upload (`image`) + incident fields (`incident_id`, `camera_id`, `camera_location`, `confidence`, `timestamp`).

## Documented Limitations of Unofficial WhatsApp Web

1. **Protocol coupling:** `whatsapp-web.js` automates WhatsApp Web via Puppeteer; upstream WhatsApp Web DOM or protocol changes may require updating `whatsapp-web.js`.
2. **Phone/session dependency:** Linked Devices sessions expire if unlinked or inactive for extended periods; if disconnected, NexGuard retains unsent incidents in `whatsapp_service/session/pending_incidents.json` and returns HTTP `503` instead of claiming delivery.
3. **Not an SLA-backed carrier:** For regulated production deployments, replace `WhatsAppWebTransport` in `whatsapp_service/dispatcher.js` with `CloudApiTransport` targeting Meta's official **WhatsApp Business Cloud API**.
