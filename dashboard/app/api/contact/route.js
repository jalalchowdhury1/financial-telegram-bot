/** POST /api/contact { email } — a visitor asks the owner to get in touch (lib/contact.js). Open to anyone; says nothing back but a status. */
import { contact } from '../../../lib/contact';

export const dynamic = 'force-dynamic';

export async function POST(request) {
    let b = {};
    try { b = await request.json(); } catch { /* not JSON: 400 below */ }
    const ip = (request.headers.get('x-forwarded-for') || 'none').split(',')[0].trim().slice(0, 60);
    return new Response(null, { status: await contact({ email: b?.email, trap: b?.trap, ip, site: 'Finance dashboard' }), headers: { 'cache-control': 'no-store' } });
}
