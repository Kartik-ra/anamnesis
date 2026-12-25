// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The two callers find each other without any server: the browser's connection description is squeezed
// into a code that one person sends to the other in any chat, and the other sends one back.

const pipe = async (bytes, through) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(through)).arrayBuffer());

export async function packInvite({ type, sdp }) {
  const z = await pipe(new TextEncoder().encode((type === 'offer' ? 'O' : 'A') + sdp), new CompressionStream('deflate-raw'));
  return btoa(String.fromCharCode(...z)).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '');
}

// Accepts the code alone or a whole link that ends in #i=<code>.
export async function unpackInvite(text, want) {
  const code = text.trim().replace(/^[\s\S]*#i=/, '').replace(/\s+/g, '');
  let s;
  try {
    if (!code || code.length > 20000) throw 0;
    const z = Uint8Array.from(atob(code.replaceAll('-', '+').replaceAll('_', '/')), (c) => c.charCodeAt(0));
    s = new TextDecoder().decode(await pipe(z, new DecompressionStream('deflate-raw')));
  } catch {
    throw new Error('That code is not complete. Copy all of it and paste it again.');
  }
  const type = s[0] === 'O' ? 'offer' : s[0] === 'A' ? 'answer' : null;
  if (!type || !s.startsWith('v=0', 1)) throw new Error('That is not an Anamnesis call code.');
  if (type !== want) throw new Error(want === 'answer' ? 'That is an invite. Paste the reply code the other person sent back.' : 'That is a reply code. Ask the other person for their invite.');
  return { type, sdp: s.slice(1) };
}
