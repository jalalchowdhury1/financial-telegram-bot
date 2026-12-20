/** POST /api/contact { email } — a visitor asks the owner to get in touch (lib/contact.js). Open to anyone; says nothing back but a status. */
import { contact } from '../../../lib/contact';

export const dynamic = 'force-dynamic';

export async function POST(request) {
    // Only this site's own page may post: a JSON content-type forces a preflight that a foreign page fails (no CORS
    // headers here), and a browser's own cross-site marker is refused outright (red team 19 Dec).
    const from = request.headers.get('sec-fetch-site');
    if (!/^application\/json\b/i.test(request.headers.get('content-type') || '') || (from && from !== 'same-origin')) return new Response(null, { status: 415, headers: { 'cache-control': 'no-store' } });
    let b = {};
    try { b = await request.json(); } catch { /* not JSON: 400 below */ }
    const ip = (request.headers.get('x-forwarded-for') || 'none').split(',')[0].trim().slice(0, 60);
    return new Response(null, { status: await contact({ email: b?.email, trap: b?.trap, ip, site: 'Finance dashboard' }), headers: { 'cache-control': 'no-store' } });
}
