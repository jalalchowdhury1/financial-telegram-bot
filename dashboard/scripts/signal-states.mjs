/**
 * Prints every /v2 signal's state (lib/signalStudy.js signalStates) as JSON, from the live site's baked
 * files with the sheet series carrying each one up to today, the way the dashboard joins them. Read by the
 * Mac's daily ~/.local/bin/signal-ping (one Telegram line + a Now item per new fire). Exits 1 on any failure.
 *   node dashboard/scripts/signal-states.mjs        (DASH_BASE=http://localhost:4100 for a local build)
 */
import { signalFeed } from '../lib/signalFeed.js';

console.log(JSON.stringify((await signalFeed(process.env.DASH_BASE || 'https://financial-telegram-bot-beryl.vercel.app')).states, null, 1));
