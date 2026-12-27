// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import { defineConfig } from 'vite';
import { facePart } from './scripts/face-part.mjs';

// "npm run share" serves the page on the local network, so a phone can open a message from its QR code.
const lan = {
  name: 'lan-address',
  configureServer(server) {
    server.middlewares.use('/lan.json', (_req, res) => {
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify({ url: server.resolvedUrls?.network?.[0] || null }));
    });
  },
};

// Links to public files that Vite does not rewrite itself, for a site in a subfolder.
let base = '/';
const subfolder = {
  name: 'subfolder-links',
  configResolved(c) { base = c.base; },
  transformIndexHtml: { order: 'post', handler: (html) => html.replace(/(data-src|href)="\/(demo\/)/g, `$1="${base}$2`) },
};

// ANAMNESIS_BASE: where the built app will live, e.g. /anamnesis/live/ (default: the site root).
// ANAMNESIS_FACE_KEY and ANAMNESIS_ORIGIN: the published site only, so it can open the encrypted networks of the realistic face.
const { ANAMNESIS_FACE_KEY: key, ANAMNESIS_ORIGIN: origin, ANAMNESIS_BASE: at = '/' } = process.env;
export default defineConfig({
  define: { __FACE_PART__: JSON.stringify(key && origin ? facePart(key, origin, at) : null) },
  base: process.env.ANAMNESIS_BASE || '/',
  plugins: [lan, subfolder],
  build: { rollupOptions: { input: ['index.html', 'call.html', 'message.html', 'shrink.html', 'viewer-test.html'] } },
});
